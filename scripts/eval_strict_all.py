"""Strict, repeat-free, .csv-free subSDTW evaluation across all 8 full test tracks.

Compares identically on the same (full_audio, snippet.krn) -> [t_start, t_end] task:
1. Model:    raw audio -> ResNetAligner (best.pt) -> subSDTW against raw .krn
2. Baseline: raw audio -> pure librosa.feature.chroma_cqt -> subSDTW against raw .krn

Graded strictly against [gt_t0, gt_t1] matched from hidden QuartSet snippet.wav
(no MusicNet .csv files and no repeat-matching rules).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
from ddtw import subSDTW

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model import ResNetAligner  # noqa: E402
from src.quartset_data import (  # noqa: E402
    DEFAULT_BINS_PER_OCTAVE,
    DEFAULT_DATA_ROOT,
    DEFAULT_FMIN_NOTE,
    DEFAULT_HOP_LENGTH,
    DEFAULT_N_CQT_BINS,
    DEFAULT_NUM_OCTAVES,
    DEFAULT_SAMPLE_RATE,
)
from train import compute_pairwise_cost  # noqa: E402


def read_audio_mono(path: Path) -> Tuple[np.ndarray, int]:
    """Read WAV or MP3 audio cleanly as mono float32 along with native sample rate."""
    try:
        audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return audio.mean(axis=1).astype(np.float32, copy=False), int(sr)
    except Exception:
        audio, sr = librosa.load(str(path), sr=None, mono=True)
        return audio.astype(np.float32, copy=False), int(sr)


def extract_features_from_mono(mono_native: np.ndarray, native_sr: int) -> Tuple[torch.Tensor, np.ndarray]:
    """Return (z-scored 288-bin log-CQT for ResNetAligner, 22050 Hz mono for chroma_cqt)."""
    mono_22k = (
        librosa.resample(mono_native, orig_sr=native_sr, target_sr=DEFAULT_SAMPLE_RATE)
        if native_sr != DEFAULT_SAMPLE_RATE
        else mono_native
    ).astype(np.float32, copy=False)

    cqt = np.abs(
        librosa.cqt(
            mono_22k,
            sr=DEFAULT_SAMPLE_RATE,
            hop_length=DEFAULT_HOP_LENGTH,
            fmin=librosa.note_to_hz(DEFAULT_FMIN_NOTE),
            n_bins=DEFAULT_N_CQT_BINS,
            bins_per_octave=DEFAULT_BINS_PER_OCTAVE,
        )
    )
    log_cqt = np.log1p(cqt).T.astype(np.float32)
    mean = log_cqt.mean(axis=0, keepdims=True)
    std = np.maximum(log_cqt.std(axis=0, keepdims=True), 1e-5)
    norm_cqt = torch.from_numpy((log_cqt - mean) / std)
    return norm_cqt, mono_22k


def extract_pure_librosa_chroma(
    mono_22k: np.ndarray,
    time_downsample: int = 2,
) -> torch.Tensor:
    """Compute pure DSP librosa.feature.chroma_cqt baseline matched to ResNet's frame grid."""
    chroma = librosa.feature.chroma_cqt(
        y=mono_22k,
        sr=DEFAULT_SAMPLE_RATE,
        hop_length=DEFAULT_HOP_LENGTH,
        fmin=librosa.note_to_hz(DEFAULT_FMIN_NOTE),
        n_octaves=DEFAULT_NUM_OCTAVES,
        bins_per_octave=DEFAULT_BINS_PER_OCTAVE,
        n_chroma=12,
    ).T.astype(np.float32)  # (N, 12)

    tensor = torch.from_numpy(chroma).unsqueeze(0)
    if time_downsample == 2:
        if tensor.shape[1] % 2 == 1:
            tensor = torch.cat([tensor, tensor[:, -1:, :]], dim=1)
        tensor = tensor.view(1, tensor.shape[1] // 2, 2, 12).mean(dim=2)
    return tensor  # (1, N', 12)


def find_strict_ground_truth(
    full_native: np.ndarray,
    full_sr: int,
    snippet_wav_path: Path,
    decimate: int = 20,
) -> Tuple[float, float, float]:
    """Locate hidden snippet.wav inside full audio using box-downsampled NCC."""
    snip, snip_sr = read_audio_mono(snippet_wav_path)
    if snip_sr != full_sr:
        snip = librosa.resample(snip, orig_sr=snip_sr, target_sr=full_sr)

    def box_ds(x: np.ndarray, factor: int) -> np.ndarray:
        n_trim = (len(x) // factor) * factor
        return x[:n_trim].reshape(-1, factor).mean(axis=1).astype(np.float32)

    ds_full = box_ds(full_native, decimate)
    ds_snip = box_ds(snip, decimate)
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
    return best_idx / ds_sr, (best_idx + len(ds_snip)) / ds_sr, float(ncc[best_idx])


def interval_iou(a0: float, a1: float, b0: float, b1: float) -> float:
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    union = max(a1, b1) - min(a0, b0)
    return inter / union if union > 0 else 0.0


def evaluate_track(
    audio_path: Path,
    piece_id: str,
    net: ResNetAligner,
    time_downsample: int,
    step_weights: List[float],
    cost_function: str,
    zero_mean: bool,
    l2_normalize: bool,
    device: torch.device,
    backend: str,
    cuda_dev: str | None,
    cache_dir: Path,
    wav_dir: Path,
    allowed_ids: Optional[Set[str]] = None,
) -> Dict[str, object]:
    """Run strict repeat-free subSDTW localization on one full movement recording."""
    full_native, native_sr = read_audio_mono(audio_path)
    duration_sec = len(full_native) / float(native_sr)
    audio_feats, mono_22k = extract_features_from_mono(full_native, native_sr)
    audio_tensor = audio_feats.unsqueeze(0).to(device)

    with torch.no_grad():
        probs_model, len_model = net(audio_tensor)
    n_out = int(len_model[0])
    probs_model = probs_model[:, :n_out]
    probs_cqt = extract_pure_librosa_chroma(mono_22k, time_downsample=time_downsample)[:, :n_out].to(device)
    frame_sec = (DEFAULT_HOP_LENGTH / DEFAULT_SAMPLE_RATE) * (audio_feats.shape[0] / float(n_out))

    snippet_ids = sorted(
        [p.stem for p in cache_dir.glob(f"{piece_id}-*.pt") if allowed_ids is None or p.stem in allowed_ids],
        key=lambda s: int(s.split("-")[1]),
    )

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

    def run_for_feats(feats: torch.Tensor) -> List[Dict[str, float | str]]:
        rows: List[Dict[str, float | str]] = []
        for item_id in snippet_ids:
            rec = torch.load(cache_dir / f"{item_id}.pt", map_location="cpu", weights_only=False)
            target = rec["score_target"].unsqueeze(0).to(device)
            m_raw = int(target.shape[1])

            c_mat = compute_pairwise_cost(
                feats,
                target,
                cost_function=cost_function,
                list_n=torch.tensor([n_out], dtype=torch.int32, device=device),
                list_m=torch.tensor([m_raw], dtype=torch.int32, device=device),
                zero_mean=zero_mean,
                l2_normalize=l2_normalize,
                diag_weight=0.0,
            )
            c_req = c_mat.detach().requires_grad_(True)
            loss = sub_dtw(C=c_req)
            loss.backward()

            e_mat = sub_dtw.core.E_matrix[0, :n_out, :m_raw]
            matched_n = torch.nonzero(e_mat > 0, as_tuple=False)[:, 0]
            pred_t0 = float(matched_n.min().item()) * frame_sec if matched_n.numel() else 0.0
            pred_t1 = float(matched_n.max().item() + 1) * frame_sec if matched_n.numel() else 0.0

            gt_t0, gt_t1, ncc = find_strict_ground_truth(full_native, native_sr, wav_dir / f"{item_id}.wav")
            mid_pred = 0.5 * (pred_t0 + pred_t1)
            mid_gt = 0.5 * (gt_t0 + gt_t1)
            iou = interval_iou(pred_t0, pred_t1, gt_t0, gt_t1)

            rows.append(
                {
                    "item_id": item_id,
                    "m_raw": m_raw,
                    "gt_t0": gt_t0,
                    "gt_t1": gt_t1,
                    "gt_ncc": ncc,
                    "pred_t0": pred_t0,
                    "pred_t1": pred_t1,
                    "center_err_s": abs(mid_pred - mid_gt),
                    "iou": iou,
                    "hit_iou50": float(iou >= 0.5),
                    "hit_center_in_gt": float(gt_t0 <= mid_pred <= gt_t1),
                    "subsdtw_cost": float(loss.detach().item()),
                }
            )
        return rows

    rows_model = run_for_feats(probs_model)
    rows_cqt = run_for_feats(probs_cqt)

    def agg(rows: List[Dict[str, float | str]]) -> Dict[str, float]:
        ious = [float(r["iou"]) for r in rows]
        errs = [float(r["center_err_s"]) for r in rows]
        return {
            "n_clips": float(len(rows)),
            "mean_iou": float(np.mean(ious)),
            "median_iou": float(np.median(ious)),
            "mean_center_err_s": float(np.mean(errs)),
            "median_center_err_s": float(np.median(errs)),
            "hit_rate_iou50": float(np.mean([float(r["hit_iou50"]) for r in rows])),
            "hit_rate_center_in_gt": float(np.mean([float(r["hit_center_in_gt"]) for r in rows])),
        }

    return {
        "piece_id": piece_id,
        "file": audio_path.name,
        "duration_sec": duration_sec,
        "n_out_frames": n_out,
        "resnet_summary": agg(rows_model),
        "cqt_summary": agg(rows_cqt),
        "resnet_rows": rows_model,
        "cqt_rows": rows_cqt,
    }


def plot_all_tracks(track_results: List[Dict[str, object]], out_png: Path) -> None:
    """Plot strict Ground Truth vs ResNetAligner vs Pure CQT across all 8 tracks."""
    n_tracks = len(track_results)
    cols = 2
    rows = (n_tracks + 1) // 2
    fig, axes = plt.subplots(rows, cols, figsize=(16, 3.6 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, tr in zip(axes_flat, track_results):
        rm_list = tr["resnet_rows"]
        rc_list = tr["cqt_rows"]
        for i, (rm, rc) in enumerate(zip(rm_list, rc_list)):
            ax.barh(i + 0.24, rm["gt_t1"] - rm["gt_t0"], left=rm["gt_t0"], height=0.22, color="#2ca02c", label="Ground Truth" if i == 0 else "")
            ax.barh(i, rm["pred_t1"] - rm["pred_t0"], left=rm["pred_t0"], height=0.22, color="#1f77b4", label="ResNetAligner + subSDTW" if i == 0 else "")
            ax.barh(i - 0.24, rc["pred_t1"] - rc["pred_t0"], left=rc["pred_t0"], height=0.22, color="#ff7f0e", alpha=0.85, label="Pure librosa chroma_cqt + subSDTW" if i == 0 else "")

        ax.set_yticks(np.arange(len(rm_list)))
        ax.set_yticklabels([str(r["item_id"]) for r in rm_list], fontsize=8)
        ax.set_xlim(0.0, float(tr["duration_sec"]))
        ax.grid(axis="x", alpha=0.3)
        r_sum = tr["resnet_summary"]
        c_sum = tr["cqt_summary"]
        n_c = int(r_sum["n_clips"])
        ax.set_title(
            f"{tr['piece_id']} ({tr['duration_sec']:.0f}s) | "
            f"ResNet IoU={r_sum['mean_iou']:.2f} ({int(round(r_sum['hit_rate_iou50']*n_c))}/{n_c}) vs "
            f"CQT IoU={c_sum['mean_iou']:.2f} ({int(round(c_sum['hit_rate_iou50']*n_c))}/{n_c})",
            fontsize=10,
        )
        if tr is track_results[0]:
            ax.legend(loc="upper right", fontsize=8)

    for ax in axes_flat[n_tracks:]:
        ax.axis("off")

    fig.suptitle("Strict Repeat-Free subSDTW Localization Across All 8 Unseen Test Movements", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "checkpoints" / "resnet_local" / "best.pt")
    parser.add_argument("--testing-dir", type=Path, default=PROJECT_ROOT / "testing")
    parser.add_argument("--w-n", type=float, default=0.1, help="Audio-advance weight for subSDTW.")
    parser.add_argument("--w-m", type=float, default=1.0, help="Score-advance weight (1.0 allows fast N'<M_raw tracks like 2432).")
    parser.add_argument("--dedup-dataset", action=argparse.BooleanOptionalAction, default=False, help="Keep only audit_status=='unique' clips from quartset-metadata-audited.csv.")
    parser.add_argument("--out-png", type=Path, default=PROJECT_ROOT / "results" / "eval_strict_all8.png")
    parser.add_argument("--out-json", type=Path, default=PROJECT_ROOT / "results" / "eval_strict_all8.json")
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
    step_weights = [float(args.w_n), float(args.w_m), 1.0]

    cache_dir = DEFAULT_DATA_ROOT / "cache" / "chroma"
    wav_dir = DEFAULT_DATA_ROOT / "QuartSet" / "wav"

    allowed_ids: Optional[Set[str]] = None
    if args.dedup_dataset:
        audit_csv = DEFAULT_DATA_ROOT / "quartset-metadata-audited.csv"
        with open(audit_csv, encoding="utf-8-sig", newline="") as f:
            allowed_ids = {r["ID"].strip() for r in csv.DictReader(f) if r.get("audit_status", "").strip() == "unique"}

    audio_files = sorted(
        [p for p in args.testing_dir.iterdir() if p.suffix.lower() in (".wav", ".mp3", ".flac")],
        key=lambda p: p.name,
    )
    print(f"Device={device} | backend={backend} | tracks={len(audio_files)} | dedup_data={args.dedup_dataset} | step_weights={step_weights} (raw .krn, zero .csv, zero repeat-matching)")

    results = []
    for path in audio_files:
        piece_id = path.stem.split("_")[0]
        res = evaluate_track(
            path, piece_id, net, time_downsample, step_weights, cost_function, zero_mean, l2_normalize,
            device, backend, cuda_dev, cache_dir, wav_dir, allowed_ids=allowed_ids,
        )
        results.append(res)
        rs, cs = res["resnet_summary"], res["cqt_summary"]
        n_c = int(rs["n_clips"])
        print(
            f"\n[{piece_id}] {path.name} ({res['duration_sec']:.1f}s) | "
            f"ResNet: IoU={rs['mean_iou']:.3f}, hit@0.5={int(round(rs['hit_rate_iou50']*n_c))}/{n_c}, med_err={rs['median_center_err_s']:.2f}s | "
            f"CQT: IoU={cs['mean_iou']:.3f}, hit@0.5={int(round(cs['hit_rate_iou50']*n_c))}/{n_c}, med_err={cs['median_center_err_s']:.2f}s"
        )
        for rm, rc in zip(res["resnet_rows"], res["cqt_rows"]):
            print(
                f"  {rm['item_id']} | GT=[{rm['gt_t0']:6.2f},{rm['gt_t1']:6.2f}] | "
                f"ResNet=[{rm['pred_t0']:6.2f},{rm['pred_t1']:6.2f}] IoU={rm['iou']:.2f} | "
                f"CQT=[{rc['pred_t0']:6.2f},{rc['pred_t1']:6.2f}] IoU={rc['iou']:.2f}"
            )

    all_resnet = [r for res in results for r in res["resnet_rows"]]
    all_cqt = [r for res in results for r in res["cqt_rows"]]

    def agg_all(rows: List[Dict[str, float | str]]) -> Dict[str, float]:
        ious = [float(r["iou"]) for r in rows]
        errs = [float(r["center_err_s"]) for r in rows]
        return {
            "n_clips": float(len(rows)),
            "mean_iou": float(np.mean(ious)),
            "median_iou": float(np.median(ious)),
            "mean_center_err_s": float(np.mean(errs)),
            "median_center_err_s": float(np.median(errs)),
            "hit_rate_iou50": float(np.mean([float(r["hit_iou50"]) for r in rows])),
            "hit_rate_center_in_gt": float(np.mean([float(r["hit_center_in_gt"]) for r in rows])),
        }

    overall = {"ResNetAligner": agg_all(all_resnet), "PureLibrosaCQT": agg_all(all_cqt)}
    print("\n=== STRICT OVERALL (ALL 8 MOVEMENTS / 80 CLIPS, NO REPEATS, NO .CSV) ===")
    print(json.dumps(overall, indent=2))

    plot_all_tracks(results, args.out_png)
    print(f"Saved 8-track plot -> {args.out_png}")

    payload = {
        "checkpoint": str(args.checkpoint),
        "step_weights": step_weights,
        "overall": overall,
        "tracks": results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2))
    print(f"Saved JSON -> {args.out_json}")


if __name__ == "__main__":
    main()
