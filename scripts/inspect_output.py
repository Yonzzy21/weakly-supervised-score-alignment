"""Inspect ResNetAligner frame predictions, ddtw.DTW path, and dDTW C/D/E/H matrices."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from ddtw import DTW, SDTW

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model import ResNetAligner  # noqa: E402
from src.quartset_data import (  # noqa: E402
    DEFAULT_DATA_ROOT,
    DEFAULT_HOP_LENGTH,
    DEFAULT_SAMPLE_RATE,
    make_quartset_dataloaders,
)
from src.viz import plot_alignment_overview, plot_ddtw_diagnostics  # noqa: E402
from train import compute_pairwise_cost  # noqa: E402


CHROMA_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "checkpoints" / "resnet_local" / "best.pt")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--gamma", type=float, default=None, help="Override gamma for dDTW C/D/E/H diagnostic plot.")
    parser.add_argument("--out-png", type=Path, default=PROJECT_ROOT / "results" / "inspect_output.png")
    parser.add_argument("--ddtw-debug-png", type=Path, default=PROJECT_ROOT / "results" / "inspect_ddtw_matrices.png")
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cost_function = ckpt.get("cost_function", "BCE")
    zero_mean = ckpt.get("zero_mean", False)
    l2_normalize = ckpt.get("l2_normalize", False)
    step_weights = list(ckpt.get("step_weights", [1.0, 1.0, 1.0]))
    gamma = args.gamma if args.gamma is not None else float(ckpt.get("args", {}).get("gamma", 1.0))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backend = "cuda_cpp" if device.type == "cuda" else "torch"
    cuda_dev = str(device) if device.type == "cuda" else None

    net = ResNetAligner(**ckpt["model_kwargs"]).to(device)
    net.load_state_dict(ckpt["model_state"])
    net.eval()

    loaders = make_quartset_dataloaders(data_root=DEFAULT_DATA_ROOT, batch_size=1, num_workers=0, seed=42)
    sample = loaders[args.split].dataset[args.index]
    item_id = sample["item_id"]
    audio_feats = sample["audio_feats"].unsqueeze(0).to(device)
    score_target = sample["score_target"]
    measure_bounds = sample["measure_bounds"]
    list_n = torch.tensor([audio_feats.shape[1]], dtype=torch.int32)

    with torch.no_grad():
        probs, out_len = net(audio_feats, list_n)
    n_len = int(out_len[0])
    m_len = int(score_target.shape[0])
    probs = probs[0, :n_len]

    y_target = score_target.to(device)
    c_eval = compute_pairwise_cost(
        probs.unsqueeze(0),
        y_target.unsqueeze(0),
        cost_function=cost_function,
        list_n=torch.tensor([n_len], dtype=torch.int32),
        list_m=torch.tensor([m_len], dtype=torch.int32),
        zero_mean=zero_mean,
        l2_normalize=l2_normalize,
        diag_weight=0.0,
    )

    # Hard DTW alignment path via ddtw.DTW (E_matrix marks the optimal warping path)
    dtw_fn = DTW(
        cost_function=cost_function,
        global_step_weights=step_weights,
        backend=backend,
        cuda_device=cuda_dev,
        store_debug=True,
    )
    if c_eval is not None:
        c_dtw = c_eval.detach().requires_grad_(True)
        dtw_loss = dtw_fn(C=c_dtw)
    else:
        x_dtw = probs.unsqueeze(0).detach().requires_grad_(True)
        dtw_loss = dtw_fn(X=x_dtw, Y=y_target.unsqueeze(0))
    dtw_loss.backward()

    cost = dtw_fn.core.C_matrix[0, :n_len, :m_len].detach().cpu().numpy()
    path_arr = torch.nonzero(dtw_fn.core.E_matrix[0, :n_len, :m_len] > 0, as_tuple=False).cpu().numpy()

    frame_sec = (DEFAULT_HOP_LENGTH / DEFAULT_SAMPLE_RATE) * (
        audio_feats.shape[1] / float(n_len)
    )
    print(
        f"Clip: {item_id} ({args.split}[{args.index}]) | cost={cost_function} "
        f"(zero_mean={zero_mean}, l2_norm={l2_normalize}) | "
        f"audio_frames={n_len} | score_frames={m_len}"
    )
    print(f"Predicted chroma probs: min={probs.min():.3f}, max={probs.max():.3f}, mean={probs.mean():.3f}")
    print("\nPredicted measure timestamps:")
    for m_num, f_start, f_end in measure_bounds:
        in_span = path_arr[(path_arr[:, 1] >= f_start) & (path_arr[:, 1] < f_end), 0]
        if len(in_span) > 0:
            t0 = in_span.min() * frame_sec
            t1 = (in_span.max() + 1) * frame_sec
            print(f"  Measure {m_num:2d} (score frames {f_start:3d}..{f_end:3d}): {t0:5.2f}s -> {t1:5.2f}s (dur {t1-t0:.2f}s)")

    plot_alignment_overview(
        probs=probs.detach().cpu().numpy(),
        score_target=score_target.numpy(),
        cost=cost,
        path_arr=path_arr,
        chroma_names=CHROMA_NAMES,
        out_path=args.out_png,
        title_prefix=item_id,
        pred_title="Frame Chroma Probabilities",
        cost_title=f"Pairwise {cost_function} Cost Matrix + ddtw.DTW Path",
    )
    print(f"\nSaved alignment overview to {args.out_png}")

    # Generate demo_SDTW-style 2x2 C, D, E, H matrix visualization
    debug_fn = SDTW(
        cost_function=cost_function,
        gamma=gamma,
        global_step_weights=step_weights,
        backend=backend,
        cuda_device=cuda_dev,
        store_debug=True,
    )
    if c_eval is not None:
        c_dbg = c_eval.detach().requires_grad_(True)
        loss_dbg = debug_fn(C=c_dbg)
    else:
        x_dbg = probs.unsqueeze(0).detach().requires_grad_(True)
        loss_dbg = debug_fn(X=x_dbg, Y=y_target.unsqueeze(0))
    loss_dbg.backward()
    plot_ddtw_diagnostics(
        debug_fn.core,
        n_len=n_len,
        m_len=m_len,
        out_path=args.ddtw_debug_png,
        title=f"{item_id} — dDTW Matrices ({cost_function}, gamma={gamma}, loss={loss_dbg.item():.4f})",
    )
    print(f"Saved dDTW C/D/E/H diagnostics to {args.ddtw_debug_png}")


if __name__ == "__main__":
    main()
