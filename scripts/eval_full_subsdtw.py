"""Evaluate ResNetAligner vs. folded CQT baseline on unseen full-movement audio & test split.

Evaluates two complementary, non-circular benchmarks on held-out test data:
1. Full-movement subsequence localization (ddtw.subSDTW):
   Given ONLY (full.wav, snippet.krn), locate [t_pred_start, t_pred_end] inside the
   full recording, and grade against hidden waveform [t_true_start, t_true_end].
2. Held-out 80-clip test split:
   Compare unguided SDTW loss, DTW-path cosine similarity, and within-movement
   10-way cross-modal retrieval (Top-1, Top-3, MRR) against folded raw log-CQT chroma.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from ddtw import DTW, SDTW, subSDTW

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model import ResNetAligner  # noqa: E402
from src.quartset_data import (  # noqa: E402
    DEFAULT_BINS_PER_OCTAVE,
    DEFAULT_DATA_ROOT,
    DEFAULT_HOP_LENGTH,
    DEFAULT_SAMPLE_RATE,
    extract_audio_features,
    make_quartset_dataloaders,
)
from train import compute_pairwise_cost, deduplicate_score_batch  # noqa: E402


def folded_cqt_chroma(
    audio_feats: torch.Tensor,
    time_downsample: int = 2,
    bins_per_octave: int = DEFAULT_BINS_PER_OCTAVE,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build baseline 12-dim chroma directly by folding 288-bin log-CQT across octaves.

    Matches ResNetAligner's output frame grid ((N + 1) // 2 when time_downsample=2)
    by average pooling consecutive pairs along time and folding bins mod 12.
    """
    if audio_feats.dim() == 2:
        audio_feats = audio_feats.unsqueeze(0)
    bsz, n_frames, n_bins = audio_feats.shape
    step_per_semitone = bins_per_octave // 12
    # C2 starts at pitch class C (index 0); group every 4 micro-bins -> semitones, then fold octaves
    semitones = audio_feats.view(bsz, n_frames, n_bins // step_per_semitone, step_per_semitone).mean(dim=-1)
    n_oct = semitones.shape[2] // 12
    chroma = semitones[:, :, : n_oct * 12].view(bsz, n_frames, n_oct, 12).mean(dim=2)

    if time_downsample == 2:
        if n_frames % 2 == 1:
            chroma = torch.cat([chroma, chroma[:, -1:, :]], dim=1)
        chroma = chroma.view(bsz, chroma.shape[1] // 2, 2, 12).mean(dim=2)

    out_len = (n_frames + (time_downsample - 1)) // time_downsample
    return chroma, torch.tensor([out_len], dtype=torch.int32, device=audio_feats.device)


def find_snippet_ground_truth(
    full_wav: np.ndarray,
    full_sr: int,
    snippet_wav_path: Path,
    decimate: int = 20,
) -> Tuple[float, float, float]:
    """Find ground-truth [t_start, t_end] of hidden snippet.wav inside full.wav via anti-aliased NCC."""
    snip, snip_sr = sf.read(str(snippet_wav_path), dtype="float32")
    if snip.ndim == 2:
        snip = snip.mean(axis=1)
    if snip_sr != full_sr:
        raise ValueError(f"Sample rate mismatch: full={full_sr}, snippet={snip_sr}")

    def box_downsample(x: np.ndarray, factor: int) -> np.ndarray:
        n_trim = (len(x) // factor) * factor
        return x[:n_trim].reshape(-1, factor).mean(axis=1).astype(np.float32)

    ds_full = box_downsample(full_wav, decimate)
    ds_snip = box_downsample(snip, decimate)
    ds_snip = ds_snip - ds_snip.mean()
    ds_sr = full_sr / decimate

    n_fft = 1 << int(np.ceil(np.log2(len(ds_full) + len(ds_snip))))
    corr = np.fft.irfft(
        np.fft.rfft(ds_full, n=n_fft) * np.fft.rfft(ds_snip[::-1], n=n_fft),
        n=n_fft,
    )[len(ds_snip) - 1 : len(ds_full)]

    full_sq = np.concatenate([[0.0], np.cumsum(ds_full.astype(np.float64) ** 2)])
    win_sq = full_sq[len(ds_snip) :] - full_sq[: len(ds_full) - len(ds_snip) + 1]
    snip_norm = float(np.sqrt(np.sum(ds_snip.astype(np.float64) ** 2)) + 1e-12)
    ncc = corr / (snip_norm * np.sqrt(np.maximum(win_sq, 1e-12)))

    best_idx = int(np.argmax(ncc))
    t0 = best_idx / ds_sr
    t1 = (best_idx + len(ds_snip)) / ds_sr
    return t0, t1, float(ncc[best_idx])


def interval_iou(a0: float, a1: float, b0: float, b1: float) -> float:
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    union = max(a1, b1) - min(a0, b0)
    return inter / union if union > 0 else 0.0


def load_musicnet_frame_chroma(
    csv_path: Path,
    n_frames: int,
    frame_sec: float,
    musicnet_sr: int = 44100,
) -> np.ndarray:
    """Rasterize MusicNet note CSV intervals into frame-level `(n_frames, 12)` binary chroma."""
    gt = np.zeros((n_frames, 12), dtype=np.float32)
    with open(csv_path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            t0 = int(row["start_time"]) / float(musicnet_sr)
            t1 = int(row["end_time"]) / float(musicnet_sr)
            pc = int(row["note"]) % 12
            f0 = max(0, min(n_frames - 1, int(np.floor(t0 / frame_sec))))
            f1 = max(f0 + 1, min(n_frames, int(np.ceil(t1 / frame_sec))))
            gt[f0:f1, pc] = 1.0
    return gt


def _binary_ap(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute micro-averaged Average Precision without requiring scikit-learn."""
    order = np.argsort(-y_score, kind="mergesort")
    yt = y_true[order]
    n_pos = float(yt.sum())
    if n_pos <= 0:
        return 0.0
    tp = np.cumsum(yt)
    ranks = np.arange(1, len(yt) + 1, dtype=np.float64)
    return float((tp[yt > 0] / ranks[yt > 0]).sum() / n_pos)


def evaluate_frame_transcription(
    preds: np.ndarray,
    gt_chroma: np.ndarray,
    is_prob: bool,
) -> Dict[str, float]:
    """Evaluate frame-level multi-label chroma accuracy across the full movement recording."""
    # Restrict to active frames (matches MusicNet / 03_eval frame scoring, ignoring trailing silence)
    p_flat = preds.reshape(-1)
    y_flat = gt_chroma.reshape(-1)

    x_c = preds - preds.mean(axis=-1, keepdims=True)
    y_c = gt_chroma - gt_chroma.mean(axis=-1, keepdims=True)
    x_norm = np.linalg.norm(x_c, axis=-1)
    y_norm = np.linalg.norm(y_c, axis=-1)
    valid = y_norm > 1e-6
    cos_sim = float(
        np.mean((x_c[valid] * y_c[valid]).sum(axis=-1) / np.maximum(x_norm[valid] * y_norm[valid], 1e-6))
    )

    ap = _binary_ap(y_flat, p_flat)
    out: Dict[str, float] = {"cosine_sim": cos_sim, "average_precision": ap}

    if is_prob:
        pred_bin = (preds >= 0.5).astype(np.float32)
        tp = float((pred_bin * gt_chroma).sum())
        fp = float((pred_bin * (1.0 - gt_chroma)).sum())
        fn = float(((1.0 - pred_bin) * gt_chroma).sum())
        prec = tp / max(1.0, tp + fp)
        rec = tp / max(1.0, tp + fn)
        f1 = 2.0 * prec * rec / max(1e-8, prec + rec)
        out.update({"precision_0.5": prec, "recall_0.5": rec, "f1_0.5": f1})
    else:
        # Best F1 over thresholds so uncalibrated raw CQT features are scored fairly
        best_f1, best_p, best_r = 0.0, 0.0, 0.0
        for th in np.linspace(-0.5, 1.5, 21):
            pb = (preds >= th).astype(np.float32)
            tp = float((pb * gt_chroma).sum())
            fp = float((pb * (1.0 - gt_chroma)).sum())
            fn = float(((1.0 - pb) * gt_chroma).sum())
            p = tp / max(1.0, tp + fp)
            r = tp / max(1.0, tp + fn)
            f1 = 2.0 * p * r / max(1e-8, p + r)
            if f1 > best_f1:
                best_f1, best_p, best_r = f1, p, r
        out.update({"precision_best": best_p, "recall_best": best_r, "f1_best": best_f1})
    return out


def find_score_repeats_from_gt_chroma(
    gt_chroma: np.ndarray,
    gt_t0: float,
    gt_t1: float,
    frame_sec: float,
    min_sep_sec: float = 15.0,
    min_cos: float = 0.72,
) -> List[Tuple[float, float, float]]:
    """Detect repeat occurrences (e.g. Scherzo Da Capo) in gt_chroma using blurred frame matching."""
    n_tot = gt_chroma.shape[0]
    f0 = max(0, min(n_tot - 2, int(round(gt_t0 / frame_sec))))
    f1 = max(f0 + 1, min(n_tot, int(round(gt_t1 / frame_sec))))
    win = f1 - f0

    # Mild temporal box blur (+/-2 frames ≈ ±93ms) absorbs slight live repeat rubato
    kernel = np.ones((5, 1), dtype=np.float32) / 5.0
    blurred = np.pad(gt_chroma, ((2, 2), (0, 0)), mode="edge")
    sm = sum(blurred[k : k + n_tot] * kernel[k] for k in range(5))

    q = sm[f0:f1]
    q_norm = float(np.linalg.norm(q) + 1e-8)
    scores = np.zeros(max(1, n_tot - win + 1), dtype=np.float32)
    for idx in range(len(scores)):
        seg = sm[idx : idx + win]
        scores[idx] = float((seg * q).sum() / (q_norm * (np.linalg.norm(seg) + 1e-8)))

    min_sep_frames = int(round(min_sep_sec / frame_sec))
    repeats: List[Tuple[float, float, float]] = [(gt_t0, gt_t1, 1.0)]
    masked = scores.copy()
    masked[max(0, f0 - min_sep_frames) : min(len(masked), f0 + min_sep_frames)] = -1.0
    while True:
        pk = int(np.argmax(masked))
        val = float(masked[pk])
        if val < min_cos:
            break
        repeats.append((pk * frame_sec, (pk + win) * frame_sec, val))
        masked[max(0, pk - min_sep_frames) : min(len(masked), pk + min_sep_frames)] = -1.0
    return repeats


def run_subseq_localization(
    probs: torch.Tensor,
    frame_sec: float,
    snippet_ids: List[str],
    cache_dir: Path,
    wav_dir: Path,
    full_wav: np.ndarray,
    full_sr: int,
    step_weights: List[float],
    cost_function: str,
    zero_mean: bool,
    l2_normalize: bool,
    dedup_score: bool,
    backend: str,
    cuda_dev: str | None,
    gt_chroma: Optional[np.ndarray] = None,
) -> Tuple[List[Dict[str, object]], List[np.ndarray]]:
    """Run subSDTW(sub_X=True, sub_Y=False) for each snippet .krn inside full recording probs."""
    sub_dtw = subSDTW(
        cost_function=cost_function,
        min_function="hardmin",
        global_step_weights=step_weights,
        normalization="none",
        backend=backend,
        cuda_device=cuda_dev,
        store_debug=True,
        sub_X=True,
        sub_Y=False,
        compensate_subseq=False,
    )

    n_out = int(probs.shape[1])
    rows: List[Dict[str, object]] = []
    end_curves: List[np.ndarray] = []

    for item_id in snippet_ids:
        rec = torch.load(cache_dir / f"{item_id}.pt", map_location="cpu", weights_only=False)
        target = rec["score_target"].unsqueeze(0).to(probs.device)
        list_m = torch.tensor([target.shape[1]], dtype=torch.int32, device=probs.device)
        if dedup_score:
            eval_t, eval_m_t = deduplicate_score_batch(target, list_m)
        else:
            eval_t, eval_m_t = target, list_m
        m_eval = int(eval_m_t[0])

        c_mat = compute_pairwise_cost(
            probs,
            eval_t,
            cost_function=cost_function,
            list_n=torch.tensor([n_out], dtype=torch.int32, device=probs.device),
            list_m=eval_m_t,
            zero_mean=zero_mean,
            l2_normalize=l2_normalize,
            diag_weight=0.0,
        )
        c_req = c_mat.detach().requires_grad_(True)
        loss = sub_dtw(C=c_req)
        loss.backward()

        e_mat = sub_dtw.core.E_matrix[0, :n_out, :m_eval]
        d_end = sub_dtw.core.D_matrix[0, :n_out, m_eval - 1].detach().cpu().numpy()
        matched_n = torch.nonzero(e_mat > 0, as_tuple=False)[:, 0]
        pred_t0 = float(matched_n.min().item()) * frame_sec if matched_n.numel() else 0.0
        pred_t1 = float(matched_n.max().item() + 1) * frame_sec if matched_n.numel() else 0.0

        gt_t0, gt_t1, ncc = find_snippet_ground_truth(full_wav, full_sr, wav_dir / f"{item_id}.wav")
        mid_pred = 0.5 * (pred_t0 + pred_t1)
        mid_gt = 0.5 * (gt_t0 + gt_t1)
        iou = interval_iou(pred_t0, pred_t1, gt_t0, gt_t1)

        occ_list = (
            find_score_repeats_from_gt_chroma(gt_chroma, gt_t0, gt_t1, frame_sec)
            if gt_chroma is not None
            else [(gt_t0, gt_t1, 1.0)]
        )
        best_rep_t0, best_rep_t1, best_iou = max(
            ((o0, o1, interval_iou(pred_t0, pred_t1, o0, o1)) for o0, o1, _ in occ_list),
            key=lambda x: x[2],
        )
        rep_center_err = min(abs(mid_pred - 0.5 * (o0 + o1)) for o0, o1, _ in occ_list)

        rows.append(
            {
                "item_id": item_id,
                "m_eval": m_eval,
                "gt_t0": gt_t0,
                "gt_t1": gt_t1,
                "gt_ncc": ncc,
                "repeat_windows": [[round(o0, 2), round(o1, 2), round(sc, 3)] for o0, o1, sc in occ_list[1:]],
                "pred_t0": pred_t0,
                "pred_t1": pred_t1,
                "start_err_s": abs(pred_t0 - gt_t0),
                "end_err_s": abs(pred_t1 - gt_t1),
                "center_err_s": abs(mid_pred - mid_gt),
                "iou": iou,
                "repeat_aware_iou": best_iou,
                "repeat_aware_center_err_s": rep_center_err,
                "hit_iou50": float(iou >= 0.5),
                "hit_repeat_iou50": float(best_iou >= 0.5),
                "hit_center_in_gt": float(gt_t0 <= mid_pred <= gt_t1),
                "subsdtw_cost": float(loss.detach().item()),
            }
        )
        end_curves.append(d_end)

    return rows, end_curves


def evaluate_test_split(
    net: ResNetAligner,
    time_downsample: int,
    step_weights: List[float],
    cost_function: str,
    zero_mean: bool,
    l2_normalize: bool,
    gamma: float,
    device: torch.device,
    backend: str,
    cuda_dev: str | None,
) -> Dict[str, Dict[str, float]]:
    """Run held-out 80-clip test evaluation + 10-way within-movement cross-modal retrieval."""
    loaders = make_quartset_dataloaders(data_root=DEFAULT_DATA_ROOT, batch_size=1, num_workers=0, seed=42)
    test_ds = loaders["test"].dataset

    sdtw_fn = SDTW(
        cost_function=cost_function,
        gamma=gamma,
        global_step_weights=step_weights,
        normalization="N",
        backend=backend,
        cuda_device=cuda_dev,
    )
    hard_dtw = DTW(
        cost_function=cost_function,
        global_step_weights=step_weights,
        normalization="N",
        backend=backend,
        cuda_device=cuda_dev,
        store_debug=True,
    )

    cached_items = []
    with torch.no_grad():
        for i in range(len(test_ds)):
            s = test_ds[i]
            item_id = str(s["item_id"])
            piece = item_id.split("-")[0]
            audio = s["audio_feats"].unsqueeze(0).to(device)
            list_n = torch.tensor([audio.shape[1]], dtype=torch.int32, device=device)
            probs_model, len_model = net(audio, list_n)
            probs_base, len_base = folded_cqt_chroma(audio, time_downsample=time_downsample)

            target = s["score_target"].unsqueeze(0).to(device)
            list_m = torch.tensor([target.shape[1]], dtype=torch.int32, device=device)
            dedup_t, dedup_m = deduplicate_score_batch(target, list_m)

            cached_items.append(
                {
                    "item_id": item_id,
                    "piece": piece,
                    "probs_model": probs_model[:, : int(len_model[0])],
                    "probs_base": probs_base[:, : int(len_base[0])],
                    "n_len": len_model.cpu(),
                    "dedup_t": dedup_t,
                    "dedup_m": dedup_m.cpu(),
                }
            )

    summary: Dict[str, Dict[str, float]] = {}
    by_piece: Dict[str, List[int]] = {}
    for idx, it in enumerate(cached_items):
        by_piece.setdefault(it["piece"], []).append(idx)

    for tag, feat_key in [("ResNetAligner", "probs_model"), ("FoldedCQT_Baseline", "probs_base")]:
        losses = []
        path_cosines = []
        top1_hits = 0
        top3_hits = 0
        mrr_sum = 0.0
        total_q = 0

        for idx, it in enumerate(cached_items):
            x = it[feat_key]
            y = it["dedup_t"]
            ln = it["n_len"].to(device)
            lm = it["dedup_m"].to(device)

            c_mat = compute_pairwise_cost(
                x, y, cost_function=cost_function, list_n=ln, list_m=lm,
                zero_mean=zero_mean, l2_normalize=l2_normalize, diag_weight=0.0,
            )
            with torch.no_grad():
                losses.append(float(sdtw_fn(C=c_mat, list_N=ln, list_M=lm).item()))

            c_req = c_mat.detach().requires_grad_(True)
            hard_dtw(C=c_req, list_N=ln, list_M=lm).backward()
            e_mat = hard_dtw.core.E_matrix[0, : int(ln[0]), : int(lm[0])]
            pairs = torch.nonzero(e_mat > 0, as_tuple=False)
            x_norm = F.normalize(x[0] - x[0].mean(dim=-1, keepdim=True), p=2, dim=-1, eps=1e-6)
            y_norm = F.normalize(y[0] - y[0].mean(dim=-1, keepdim=True), p=2, dim=-1, eps=1e-6)
            cos_vals = (x_norm[pairs[:, 0]] * y_norm[pairs[:, 1]]).sum(dim=-1)
            path_cosines.append(float(cos_vals.mean().item()))

            # 10-way within-movement retrieval (query audio vs all excerpts of same movement)
            cand_indices = by_piece[it["piece"]]
            cand_scores = []
            with torch.no_grad():
                for c_idx in cand_indices:
                    cand = cached_items[c_idx]
                    c_pair = compute_pairwise_cost(
                        x, cand["dedup_t"], cost_function=cost_function,
                        list_n=ln, list_m=cand["dedup_m"].to(device),
                        zero_mean=zero_mean, l2_normalize=l2_normalize, diag_weight=0.0,
                    )
                    score = float(sdtw_fn(C=c_pair, list_N=ln, list_M=cand["dedup_m"].to(device)).item())
                    cand_scores.append((score, c_idx))
            cand_scores.sort(key=lambda t: t[0])
            rank = next(r + 1 for r, (_, ci) in enumerate(cand_scores) if ci == idx)
            top1_hits += int(rank == 1)
            top3_hits += int(rank <= 3)
            mrr_sum += 1.0 / rank
            total_q += 1

        summary[tag] = {
            "num_clips": float(total_q),
            "mean_sdtw_loss": float(np.mean(losses)),
            "mean_path_cosine": float(np.mean(path_cosines)),
            "within_piece_top1": top1_hits / max(1, total_q),
            "within_piece_top3": top3_hits / max(1, total_q),
            "within_piece_mrr": mrr_sum / max(1, total_q),
        }

    return summary


def plot_subseq_results(
    rows_model: List[Dict[str, object]],
    rows_base: List[Dict[str, object]],
    curves_model: List[np.ndarray],
    curves_base: List[np.ndarray],
    duration_sec: float,
    frame_sec: float,
    out_png: Path,
) -> None:
    """Visualize ground-truth (including repeats) vs. predicted excerpt locations + matching curves."""
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), gridspec_kw={"height_ratios": [1.3, 1.0]})

    ax0 = axes[0]
    y_pos = np.arange(len(rows_model))
    rep_labeled = False
    for i, (rm, rb) in enumerate(zip(rows_model, rows_base)):
        ax0.barh(i + 0.22, rm["gt_t1"] - rm["gt_t0"], left=rm["gt_t0"], height=0.2, color="#2ca02c", label="Ground Truth (exposition cut)" if i == 0 else "")
        for r0, r1, _ in rm.get("repeat_windows", []):
            ax0.barh(
                i + 0.22, r1 - r0, left=r0, height=0.2,
                color="none", edgecolor="#2ca02c", linestyle="--", linewidth=1.3,
                label="Ground Truth Repeat (Da Capo)" if not rep_labeled else "",
            )
            rep_labeled = True
        ax0.barh(i, rm["pred_t1"] - rm["pred_t0"], left=rm["pred_t0"], height=0.2, color="#1f77b4", label="ResNetAligner + subSDTW (raw dur)" if i == 0 else "")
        ax0.barh(i - 0.22, rb["pred_t1"] - rb["pred_t0"], left=rb["pred_t0"], height=0.2, color="#ff7f0e", alpha=0.85, label="Folded CQT Baseline + subSDTW" if i == 0 else "")

    ax0.set_yticks(y_pos)
    ax0.set_yticklabels([str(r["item_id"]) for r in rows_model])
    ax0.set_xlim(0.0, duration_sec)
    ax0.set_xlabel("Time inside full 1932.wav recording (s)")
    ax0.set_title("Unseen Movement 1932 — Snippet Score (.krn, raw duration) Localization Inside Full 250s Audio")
    ax0.grid(axis="x", alpha=0.3)
    ax0.legend(loc="upper right")

    ax1 = axes[1]
    t_axis = np.arange(len(curves_model[0])) * frame_sec
    for idx, color in [(0, "#1f77b4"), (6, "#d62728")]:
        if idx < len(curves_model):
            r = rows_model[idx]
            curve = curves_model[idx]
            finite = np.isfinite(curve) & (curve < 1e15)
            norm = np.full_like(curve, np.nan)
            norm[finite] = -(curve[finite] / max(1, int(r["m_eval"])))
            ax1.plot(t_axis, norm, color=color, linewidth=1.2, label=f"{r['item_id']} -D_end/M (pred=[{r['pred_t0']:.1f},{r['pred_t1']:.1f}s])")
            ax1.axvspan(r["gt_t0"], r["gt_t1"], color=color, alpha=0.14, label=f"{r['item_id']} GT [{r['gt_t0']:.1f},{r['gt_t1']:.1f}s]")

    ax1.set_xlim(0.0, duration_sec)
    ax1.set_xlabel("Audio time (s)")
    ax1.set_ylabel("Subsequence Match Score (-D_end / M_raw)")
    ax1.set_title("Subsequence Detection Score Curve Across Full 250s Recording (peaks mark snippet end)")
    ax1.grid(alpha=0.3)
    ax1.legend(loc="lower right", ncol=2, fontsize=9)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def main() -> None:
    default_labels_dir = Path("/scratch/yd3245/projects/thesis/quartset-pipeline/musicnet_quartets/labels")
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "checkpoints" / "resnet_local" / "best.pt")
    parser.add_argument("--full-wav", type=Path, default=PROJECT_ROOT / "testing" / "1932.wav")
    parser.add_argument("--piece-id", type=str, default="1932")
    parser.add_argument("--labels-csv", type=Path, default=None, help="Optional MusicNet note CSV for full-piece chroma & repeat eval.")
    parser.add_argument("--subseq-dedup", action="store_true", help="Use deduplicated score targets in subSDTW (default: keep raw durations).")
    parser.add_argument("--subseq-w-n", type=float, default=0.02, help="Horizontal audio-advance weight for subSDTW on raw score timing.")
    parser.add_argument("--out-png", type=Path, default=PROJECT_ROOT / "results" / "eval_1932_subsdtw.png")
    parser.add_argument("--out-json", type=Path, default=PROJECT_ROOT / "results" / "eval_summary.json")
    parser.add_argument("--skip-test-split", action="store_true", help="Skip 80-clip retrieval/test-split eval.")
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backend = "cuda_cpp" if device.type == "cuda" else "cpu_numba"
    cuda_dev = str(device) if device.type == "cuda" else None

    net = ResNetAligner(**ckpt["model_kwargs"]).to(device)
    net.load_state_dict(ckpt["model_state"])
    net.eval()

    time_downsample = int(ckpt["model_kwargs"].get("time_downsample", 2))
    cost_function = str(ckpt.get("cost_function", "MSE"))
    zero_mean = bool(ckpt.get("zero_mean", True))
    l2_normalize = bool(ckpt.get("l2_normalize", True))
    step_weights = [float(w) for w in ckpt.get("step_weights", [0.1, 1e20, 1.0])]
    subseq_step_weights = [float(args.subseq_w_n), step_weights[1], step_weights[2]]
    gamma = float(ckpt.get("args", {}).get("gamma", 0.1))

    # 1. Full-movement inference + optional frame-level MusicNet evaluation
    full_wav_np, full_sr = sf.read(str(args.full_wav), dtype="float32")
    if full_wav_np.ndim == 2:
        full_wav_np = full_wav_np.mean(axis=1)
    duration_sec = len(full_wav_np) / float(full_sr)

    audio_feats = extract_audio_features(args.full_wav).unsqueeze(0).to(device)
    with torch.no_grad():
        probs_model, len_model = net(audio_feats)
        probs_base, len_base = folded_cqt_chroma(audio_feats, time_downsample=time_downsample)

    n_out = int(len_model[0])
    probs_model = probs_model[:, :n_out]
    probs_base = probs_base[:, : int(len_base[0])]
    frame_sec = (DEFAULT_HOP_LENGTH / DEFAULT_SAMPLE_RATE) * (audio_feats.shape[1] / float(n_out))

    labels_csv = args.labels_csv
    if labels_csv is None:
        candidate_csv = default_labels_dir / f"{args.piece_id}.csv"
        if candidate_csv.is_file():
            labels_csv = candidate_csv

    gt_chroma = None
    full_frame_eval: Dict[str, Dict[str, float]] = {}
    if labels_csv is not None and labels_csv.is_file():
        gt_chroma = load_musicnet_frame_chroma(labels_csv, n_frames=n_out, frame_sec=frame_sec, musicnet_sr=full_sr)
        full_frame_eval = {
            "ResNetAligner": evaluate_frame_transcription(probs_model[0].detach().cpu().numpy(), gt_chroma, is_prob=True),
            "FoldedCQT_Baseline": evaluate_frame_transcription(probs_base[0].detach().cpu().numpy(), gt_chroma, is_prob=False),
        }
        print(f"Full-movement frame transcription vs {labels_csv.name} ({n_out} frames):")
        print(json.dumps(full_frame_eval, indent=2))

    # 2. Full-movement subsequence localization
    cache_dir = DEFAULT_DATA_ROOT / "cache" / "chroma"
    wav_dir = DEFAULT_DATA_ROOT / "QuartSet" / "wav"
    snippet_ids = sorted(
        [p.stem for p in cache_dir.glob(f"{args.piece_id}-*.pt")],
        key=lambda s: int(s.split("-")[1]),
    )

    print(
        f"Device={device} | backend={backend} | full={args.full_wav.name} ({duration_sec:.2f}s, N'={n_out}, "
        f"{frame_sec*1000:.1f}ms/frame) | subseq_dedup={args.subseq_dedup}, subseq_step_w={subseq_step_weights}"
    )
    rows_model, curves_model = run_subseq_localization(
        probs_model, frame_sec, snippet_ids, cache_dir, wav_dir,
        full_wav_np, full_sr, subseq_step_weights, cost_function, zero_mean, l2_normalize,
        args.subseq_dedup, backend, cuda_dev, gt_chroma=gt_chroma,
    )
    rows_base, curves_base = run_subseq_localization(
        probs_base, frame_sec, snippet_ids, cache_dir, wav_dir,
        full_wav_np, full_sr, subseq_step_weights, cost_function, zero_mean, l2_normalize,
        args.subseq_dedup, backend, cuda_dev, gt_chroma=gt_chroma,
    )

    print("\n=== Full-Movement subSDTW Localization (snippet.krn -> 1932.wav) ===")
    for rm, rb in zip(rows_model, rows_base):
        reps = f" | repeats={rm['repeat_windows']}" if rm["repeat_windows"] else ""
        print(
            f"  {rm['item_id']} (M={rm['m_eval']}) | GT=[{rm['gt_t0']:6.2f}, {rm['gt_t1']:6.2f}]{reps} | "
            f"ResNet=[{rm['pred_t0']:6.2f}, {rm['pred_t1']:6.2f}] (IoU={rm['iou']:.2f}, rep_IoU={rm['repeat_aware_iou']:.2f}) | "
            f"CQT_Base=[{rb['pred_t0']:6.2f}, {rb['pred_t1']:6.2f}] (IoU={rb['iou']:.2f}, rep_IoU={rb['repeat_aware_iou']:.2f})"
        )

    def agg_subseq(rows: List[Dict[str, object]]) -> Dict[str, float]:
        return {
            "mean_iou": float(np.mean([float(r["iou"]) for r in rows])),
            "mean_repeat_aware_iou": float(np.mean([float(r["repeat_aware_iou"]) for r in rows])),
            "mean_center_err_s": float(np.mean([float(r["center_err_s"]) for r in rows])),
            "mean_repeat_aware_center_err_s": float(np.mean([float(r["repeat_aware_center_err_s"]) for r in rows])),
            "hit_rate_iou50": float(np.mean([float(r["hit_iou50"]) for r in rows])),
            "hit_rate_repeat_iou50": float(np.mean([float(r["hit_repeat_iou50"]) for r in rows])),
        }

    subseq_summary = {"ResNetAligner": agg_subseq(rows_model), "FoldedCQT_Baseline": agg_subseq(rows_base)}
    print("\nSubsequence summary:", json.dumps(subseq_summary, indent=2))

    plot_subseq_results(rows_model, rows_base, curves_model, curves_base, duration_sec, frame_sec, args.out_png)
    print(f"Saved localization plot -> {args.out_png}")

    # 3. 80-clip held-out test split evaluation + 10-way within-movement retrieval
    test_summary: Dict[str, Dict[str, float]] = {}
    if not args.skip_test_split:
        test_summary = evaluate_test_split(
            net, time_downsample, step_weights, cost_function, zero_mean, l2_normalize, gamma,
            device, backend, cuda_dev,
        )
        print("\n=== Held-Out 80-Clip Test Split Summary ===")
        print(json.dumps(test_summary, indent=2))

    out_payload = {
        "checkpoint": str(args.checkpoint),
        "full_wav": str(args.full_wav),
        "full_movement_frame_transcription": full_frame_eval,
        "subseq_summary": subseq_summary,
        "subseq_per_clip_resnet": rows_model,
        "subseq_per_clip_baseline": rows_base,
        "test_split_summary": test_summary,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out_payload, indent=2))
    print(f"Saved JSON metrics -> {args.out_json}")


if __name__ == "__main__":
    main()
