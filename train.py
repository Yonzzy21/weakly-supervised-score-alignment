"""Train ResNetAligner on QuartSet audio-score pairs using differentiable DTW (ddtw).

Examples
--------
1) Quick 1-batch overfit sanity check inside the ddtw Singularity container:
   python train.py --overfit-batches 1 --epochs 15 --batch-size 4

2) Full training run (288-bin C2-B7 CQT -> 12-dim chroma, cuda_cpp backend):
   python train.py --epochs 40 --batch-size 8 --lr 3e-4 --gamma 1.0
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
import yaml
from ddtw import SDTW, smoothDTW, sparseDTW

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model import ResNetAligner  # noqa: E402
from src.quartset_data import DEFAULT_DATA_ROOT, make_quartset_dataloaders  # noqa: E402
from src.viz import plot_ddtw_diagnostics  # noqa: E402


LOSS_REGISTRY = {
    "sdtw": SDTW,
    "smooth": smoothDTW,
    "sparse": sparseDTW,
}


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_criterion(
    loss_type: str,
    cost_function: str,
    gamma: float,
    normalization: str,
    step_weights: Sequence[float],
    backend: str,
    device: torch.device,
    store_debug: bool = False,
) -> torch.nn.Module:
    """Instantiate the dDTW loss module on the active device.

    Notes
    -----
    - With cost_function="MSE" and L2-normalized X and Y, ||x - y||^2 = 2(1 - cos),
      putting sparse 1-note frames and dense 4-note chords on the same [0, 2]
      scale (eliminating the BCE rest/sparse-frame stalling shortcut).
    - backend="torch" defaults to CPU inside ddtw unless cuda_device is passed
      explicitly, so we forward cuda_device whenever running on CUDA.
    """
    loss_cls = LOSS_REGISTRY[loss_type]
    cuda_dev: Optional[str] = str(device) if device.type == "cuda" else None
    return loss_cls(
        cost_function=cost_function,
        gamma=float(gamma),
        global_step_weights=[float(w) for w in step_weights],
        normalization=normalization,
        backend=backend,
        cuda_device=cuda_dev,
        store_debug=store_debug,
    )


def prepare_alignment_features(
    seq: torch.Tensor,
    zero_mean: bool = True,
    l2_normalize: bool = True,
) -> torch.Tensor:
    """Apply optional per-frame centering (zero-mean) and L2 normalization."""
    out = seq - seq.mean(dim=-1, keepdim=True) if zero_mean else seq
    if l2_normalize:
        out = F.normalize(out, p=2, dim=-1, eps=1e-6)
    return out


def deduplicate_score_batch(
    score_target: torch.Tensor,
    list_m: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Collapse consecutive identical score frames per batch item (from dDTW_CTC).

    Turning sustained chords into unique chord/note transitions prevents long
    horizontal plateaus and ensures N >= M_dedup so forbidding [0,1] skips
    (SDTW-D-W) always has a valid alignment path.
    """
    bsz, _, dim = score_target.shape
    deduped = []
    new_lengths = []
    for b in range(bsz):
        m_b = int(list_m[b])
        seq = score_target[b, :m_b]
        if m_b <= 1:
            kept = seq
        else:
            keep = torch.ones(m_b, dtype=torch.bool, device=seq.device)
            keep[1:] = (seq[1:] != seq[:-1]).any(dim=-1)
            kept = seq[keep]
        deduped.append(kept)
        new_lengths.append(int(kept.shape[0]))

    max_m = max(new_lengths)
    padded = score_target.new_zeros((bsz, max_m, dim))
    for b, kept in enumerate(deduped):
        padded[b, : new_lengths[b]] = kept
    return padded, torch.tensor(new_lengths, dtype=list_m.dtype, device=list_m.device)


def compute_pairwise_cost(
    probs: torch.Tensor,
    target: torch.Tensor,
    cost_function: str,
    list_n: torch.Tensor,
    list_m: torch.Tensor,
    zero_mean: bool = True,
    l2_normalize: bool = True,
    diag_weight: float = 0.0,
) -> Optional[torch.Tensor]:
    """Build custom (B, N, M) cost matrix when centering/diagonal guidance is active.

    Returns None when using raw built-in ddtw cost directly on (probs, target).
    """
    if cost_function == "BCE" and diag_weight <= 0.0 and not zero_mean and not l2_normalize:
        return None

    x_in = prepare_alignment_features(probs, zero_mean=zero_mean, l2_normalize=l2_normalize)
    y_in = prepare_alignment_features(target, zero_mean=zero_mean, l2_normalize=l2_normalize)

    if cost_function == "MSE":
        x_sq = (x_in ** 2).sum(dim=-1, keepdim=True)
        y_sq = (y_in ** 2).sum(dim=-1, keepdim=True).transpose(1, 2)
        # Keep a tiny >0 floor so 1e20 step weights cannot multiply by exact 0.0
        cost = (x_sq + y_sq - 2.0 * torch.bmm(x_in, y_in.transpose(1, 2))).clamp(min=1e-5)
    else:
        p = probs.clamp(1e-6, 1.0 - 1e-6)
        log_p = torch.log(p)
        log_1mp = torch.log(1.0 - p)
        cost = -(
            torch.bmm(log_p, target.transpose(1, 2))
            + torch.bmm(log_1mp, (1.0 - target).transpose(1, 2))
        )

    if diag_weight > 0.0:
        bsz, max_n, max_m = cost.shape
        n_idx = torch.arange(max_n, device=cost.device, dtype=cost.dtype).unsqueeze(0)
        m_idx = torch.arange(max_m, device=cost.device, dtype=cost.dtype).unsqueeze(0)
        n_denom = (list_n.to(device=cost.device, dtype=cost.dtype) - 1.0).clamp(min=1.0).unsqueeze(1)
        m_denom = (list_m.to(device=cost.device, dtype=cost.dtype) - 1.0).clamp(min=1.0).unsqueeze(1)
        u = (n_idx / n_denom).unsqueeze(2)  # (B, N, 1)
        v = (m_idx / m_denom).unsqueeze(1)  # (B, 1, M)
        cost = cost + diag_weight * ((u - v) ** 2)

    return cost


def scheduled_diag_weight(epoch: int, diag_weight: float, warmup_epochs: int) -> float:
    """Linearly decay diagonal guide from diag_weight (epoch 1) to 0.0 after warmup_epochs."""
    if diag_weight <= 0.0 or warmup_epochs <= 0 or epoch > warmup_epochs:
        return 0.0
    return diag_weight * (1.0 - (epoch - 1) / float(warmup_epochs))


def save_debug_diagnostics(
    model: ResNetAligner,
    sample: Dict[str, object],
    debug_criterion: torch.nn.Module,
    device: torch.device,
    cost_function: str,
    zero_mean: bool,
    l2_normalize: bool,
    dedup_score: bool,
    diag_weight: float,
    out_path: Path,
    title: str,
) -> Path:
    """Run eval forward + dDTW-only backward with store_debug=True and restore model mode."""
    was_training = model.training
    model.eval()
    try:
        audio_feats = sample["audio_feats"].unsqueeze(0).to(device)
        score_target = sample["score_target"].unsqueeze(0).to(device)
        list_n = torch.tensor([audio_feats.shape[1]], dtype=torch.int32)
        list_m = torch.tensor([score_target.shape[1]], dtype=torch.int32)
        if dedup_score:
            score_target, list_m = deduplicate_score_batch(score_target, list_m)

        with torch.no_grad():
            probs, out_lengths = model(audio_feats, list_n)

        # Detach model output so backward only computes dDTW E/H diagnostic matrices.
        probs_dbg = probs.detach().requires_grad_(True)
        with torch.enable_grad():
            custom_c = compute_pairwise_cost(
                probs_dbg,
                score_target,
                cost_function=cost_function,
                list_n=out_lengths,
                list_m=list_m,
                zero_mean=zero_mean,
                l2_normalize=l2_normalize,
                diag_weight=diag_weight,
            )
            if custom_c is not None:
                loss = debug_criterion(C=custom_c, list_N=out_lengths, list_M=list_m)
            else:
                loss = debug_criterion(X=probs_dbg, Y=score_target, list_N=out_lengths, list_M=list_m)
            loss.backward()

        return plot_ddtw_diagnostics(
            debug_criterion.core,
            n_len=int(out_lengths[0]),
            m_len=int(list_m[0]),
            out_path=out_path,
            title=f"{title} (loss={loss.item():.4f})",
        )
    finally:
        model.train(was_training)


def run_epoch(
    model: ResNetAligner,
    loader: object,
    criterion: torch.nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
    grad_clip: float = 5.0,
    cost_function: str = "MSE",
    zero_mean: bool = True,
    l2_normalize: bool = True,
    dedup_score: bool = True,
    diag_weight: float = 0.0,
) -> float:
    """Run one train (optimizer given) or eval (optimizer is None) epoch."""
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    num_batches = 0
    grad_ctx = torch.enable_grad() if is_train else torch.no_grad()

    with grad_ctx:
        for batch in loader:
            audio_feats = batch["audio_feats"].to(device, non_blocking=True)
            score_target = batch["score_target"].to(device, non_blocking=True)
            list_n = batch["list_N"]
            list_m = batch["list_M"]
            if dedup_score:
                score_target, list_m = deduplicate_score_batch(score_target, list_m)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            # Keep predictions in float32 for ddtw numerical stability.
            probs, out_lengths = model(audio_feats, list_n)

            custom_c = compute_pairwise_cost(
                probs,
                score_target,
                cost_function=cost_function,
                list_n=out_lengths,
                list_m=list_m,
                zero_mean=zero_mean,
                l2_normalize=l2_normalize,
                diag_weight=diag_weight,
            )

            # Pass out_lengths (post-ResNet frame count) as list_N so dDTW ignores
            # zero-padded frames and aligns each clip strictly to its true end.
            if custom_c is not None:
                loss = criterion(C=custom_c, list_N=out_lengths, list_M=list_m)
            else:
                loss = criterion(X=probs, Y=score_target, list_N=out_lengths, list_M=list_m)

            if is_train:
                loss.backward()
                if grad_clip > 0:
                    # Clipping guards against occasional sharp soft-DTW gradient spikes.
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            total_loss += float(loss.detach().item())
            num_batches += 1

    return total_loss / max(1, num_batches)


def _load_yaml_defaults(config_path: Path) -> Dict[str, Any]:
    """Flatten nested YAML config sections into argparse destination defaults."""
    raw = yaml.safe_load(config_path.read_text()) or {}
    defaults: Dict[str, Any] = {}

    if "seed" in raw:
        defaults["seed"] = int(raw["seed"])

    data = raw.get("data", {})
    for key in ("target_mode", "batch_size", "num_workers"):
        if key in data:
            defaults[key] = data[key]
    if "dedup_dataset" in data:
        defaults["dedup_dataset"] = bool(data["dedup_dataset"])
    if "data_root" in data:
        defaults["data_root"] = Path(data["data_root"])

    model = raw.get("model", {})
    for key in (
        "time_downsample",
        "channels",
        "blocks_per_layer",
        "freq_bands_out",
        "head_dim",
        "dropout",
        "norm_groups",
    ):
        if key in model:
            defaults[key] = model[key]

    loss = raw.get("loss", {})
    for key in (
        "loss_type",
        "cost_function",
        "diag_weight",
        "diag_warmup_epochs",
        "step_weights",
        "gamma",
        "normalization",
        "backend",
    ):
        if key in loss:
            if key == "step_weights":
                defaults[key] = [float(w) for w in loss[key]]
            elif key in ("diag_weight", "gamma"):
                defaults[key] = float(loss[key])
            else:
                defaults[key] = loss[key]
    if "zero_mean" in loss:
        defaults["no_zero_mean"] = not bool(loss["zero_mean"])
    if "l2_normalize" in loss:
        defaults["no_l2_normalize"] = not bool(loss["l2_normalize"])
    if "dedup_score" in loss:
        defaults["no_dedup_score"] = not bool(loss["dedup_score"])

    training = raw.get("training", {})
    for key in ("epochs", "lr", "weight_decay", "grad_clip", "overfit_batches", "debug_every"):
        if key in training:
            defaults[key] = float(training[key]) if key in ("lr", "weight_decay", "grad_clip") else training[key]

    ckpt = raw.get("checkpoint", {})
    if "save_dir" in ckpt:
        defaults["save_dir"] = Path(ckpt["save_dir"])

    wb = raw.get("wandb", {})
    if "enabled" in wb:
        defaults["wandb"] = bool(wb["enabled"])
    if "entity" in wb:
        defaults["wandb_entity"] = wb["entity"]
    if "project" in wb:
        defaults["wandb_project"] = wb["project"]
    if "run_name" in wb:
        defaults["run_name"] = wb["run_name"]

    return defaults


def parse_args() -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, default=None, help="Path to YAML config file.")
    pre_args, remaining = pre.parse_known_args()

    parser = argparse.ArgumentParser(
        parents=[pre],
        description="Train ResNetAligner with dDTW on QuartSet.",
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--target-mode", choices=("chroma", "pianoroll"), default="chroma")
    parser.add_argument("--dedup-dataset", action=argparse.BooleanOptionalAction, default=False, help="Drop duplicate/mispaired clips via quartset-metadata-audited.csv.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--time-downsample", type=int, choices=(1, 2), default=2)
    parser.add_argument("--channels", nargs="+", type=int, default=[32, 64, 128, 128])
    parser.add_argument("--blocks-per-layer", nargs="+", type=int, default=[2, 2, 2, 2])
    parser.add_argument("--freq-bands-out", type=int, default=4)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--norm-groups", type=int, default=8)
    parser.add_argument("--loss-type", choices=tuple(LOSS_REGISTRY), default="sdtw")
    parser.add_argument("--cost-function", choices=("MSE", "BCE"), default="MSE")
    parser.add_argument("--no-zero-mean", action="store_true", help="Disable per-frame zero-mean centering.")
    parser.add_argument("--no-l2-normalize", action="store_true", help="Disable L2 normalization on X and Y for MSE.")
    parser.add_argument("--no-dedup-score", action="store_true", help="Keep consecutive identical score frames.")
    parser.add_argument("--diag-weight", type=float, default=0.5, help="Initial diagonal guide weight (decays to 0).")
    parser.add_argument("--diag-warmup-epochs", type=int, default=5, help="Epochs to decay diag_weight to 0.")
    parser.add_argument("--step-weights", nargs=3, type=float, default=[0.1, 1e20, 1.0], metavar=("W_N", "W_M", "W_DIAG"))
    parser.add_argument("--gamma", type=float, default=0.1)
    parser.add_argument("--normalization", choices=("N", "M", "NM", "none"), default="N")
    parser.add_argument("--backend", choices=("auto", "cuda_cpp", "torch", "cpu_numba"), default="auto")
    parser.add_argument("--overfit-batches", type=int, default=0, help="If >0, train/eval on only N batches.")
    parser.add_argument("--debug-every", type=int, default=5, help="Save C/D/E/H diagnostic plots every N epochs (0 disables).")
    parser.add_argument("--save-dir", type=Path, default=PROJECT_ROOT / "checkpoints" / "resnet_local")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--wandb-entity", type=str, default="yd3245-solo", help="W&B entity/team (e.g. yd3245-solo or the_distillers).")
    parser.add_argument("--wandb-project", type=str, default="quartset-ddtw")
    parser.add_argument("--run-name", type=str, default="")

    if pre_args.config is not None:
        parser.set_defaults(**_load_yaml_defaults(pre_args.config))

    args = parser.parse_args()
    return args


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders = make_quartset_dataloaders(
        data_root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        target_mode=args.target_mode,
        seed=args.seed,
        dedup_dataset=args.dedup_dataset,
    )

    sample_batch = next(iter(loaders["train"]))
    feat_bins = int(sample_batch["audio_feats"].shape[-1])
    num_classes = int(sample_batch["score_target"].shape[-1])

    model = ResNetAligner(
        num_classes=num_classes,
        channels=args.channels,
        blocks_per_layer=args.blocks_per_layer,
        time_downsample=args.time_downsample,
        freq_bands_out=args.freq_bands_out,
        head_dim=args.head_dim,
        dropout=args.dropout,
        norm_groups=args.norm_groups,
    ).to(device)

    zero_mean = (args.cost_function == "MSE") and not args.no_zero_mean
    l2_normalize = (args.cost_function == "MSE") and not args.no_l2_normalize
    dedup_score = not args.no_dedup_score
    criterion = build_criterion(
        loss_type=args.loss_type,
        cost_function=args.cost_function,
        gamma=args.gamma,
        normalization=args.normalization,
        step_weights=args.step_weights,
        backend=args.backend,
        device=device,
        store_debug=False,
    )
    debug_criterion = (
        build_criterion(
            loss_type=args.loss_type,
            cost_function=args.cost_function,
            gamma=args.gamma,
            normalization=args.normalization,
            step_weights=args.step_weights,
            backend=args.backend,
            device=device,
            store_debug=True,
        )
        if args.debug_every > 0
        else None
    )
    debug_sample = (
        loaders["train"].dataset[0] if args.overfit_batches > 0 else loaders["val"].dataset[0]
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    args.save_dir.mkdir(parents=True, exist_ok=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"Device={device} | backend={criterion.backend} | cost={args.cost_function} | "
        f"zero_mean={zero_mean} | l2_norm={l2_normalize} | dedup={dedup_score} | dedup_data={args.dedup_dataset} | "
        f"step_w={list(args.step_weights)} | diag={args.diag_weight}->0.0 ({args.diag_warmup_epochs}ep) | "
        f"gamma={args.gamma} | feat_bins={feat_bins} | num_classes={num_classes} | params={n_params:,} | "
        f"splits=(train={len(loaders['train'].dataset)}, val={len(loaders['val'].dataset)}, "
        f"test={len(loaders['test'].dataset)})"
    )

    wandb_run = None
    if args.wandb:
        import wandb

        wandb_run = wandb.init(
            entity=args.wandb_entity or None,
            project=args.wandb_project,
            name=args.run_name or None,
            config=vars(args),
        )

    best_val_loss = float("inf")
    history = []

    if args.overfit_batches > 0:
        fixed_batches = [b for _, b in zip(range(args.overfit_batches), loaders["train"])]
        train_loader = fixed_batches
        val_loader = fixed_batches
    else:
        train_loader = loaders["train"]
        val_loader = loaders["val"]

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        diag_w = scheduled_diag_weight(epoch, args.diag_weight, args.diag_warmup_epochs)
        train_loss = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer=optimizer,
            grad_clip=args.grad_clip,
            cost_function=args.cost_function,
            zero_mean=zero_mean,
            l2_normalize=l2_normalize,
            dedup_score=dedup_score,
            diag_weight=diag_w,
        )
        # Always evaluate validation on pure unguided SDTW (diag_weight=0.0)
        val_loss = run_epoch(
            model,
            val_loader,
            criterion,
            device,
            optimizer=None,
            cost_function=args.cost_function,
            zero_mean=zero_mean,
            l2_normalize=l2_normalize,
            dedup_score=dedup_score,
            diag_weight=0.0,
        )
        scheduler.step()
        elapsed = time.perf_counter() - t0
        lr_now = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch:03d}/{args.epochs:03d} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"diag_w={diag_w:.2f} | lr={lr_now:.2e} | {elapsed:.1f}s"
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "diag_weight": diag_w,
                "lr": lr_now,
                "sec": elapsed,
            }
        )
        if wandb_run is not None:
            log_payload = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "diag_weight": diag_w,
                "lr": lr_now,
            }
        else:
            log_payload = None

        if debug_criterion is not None and (
            epoch == 1 or epoch % args.debug_every == 0 or epoch == args.epochs
        ):
            # Plot unguided C/D/E/H so we can verify true alignment quality even during warmup
            debug_png = save_debug_diagnostics(
                model=model,
                sample=debug_sample,
                debug_criterion=debug_criterion,
                device=device,
                cost_function=args.cost_function,
                zero_mean=zero_mean,
                l2_normalize=l2_normalize,
                dedup_score=dedup_score,
                diag_weight=0.0,
                out_path=args.save_dir / f"ddtw_debug_epoch_{epoch:03d}.png",
                title=f"Epoch {epoch:03d} — {debug_sample['item_id']} ({args.cost_function}, gamma={args.gamma})",
            )
            if log_payload is not None:
                import wandb
                log_payload["ddtw_diagnostics"] = wandb.Image(str(debug_png))

        if wandb_run is not None and log_payload is not None:
            wandb_run.log(log_payload)

        ckpt = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "val_loss": val_loss,
            "feat_bins": feat_bins,
            "num_classes": num_classes,
            "model_kwargs": model.config,
            "cost_function": args.cost_function,
            "zero_mean": zero_mean,
            "l2_normalize": l2_normalize,
            "dedup_score": dedup_score,
            "dedup_dataset": bool(args.dedup_dataset),
            "step_weights": [float(w) for w in args.step_weights],
            "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        }
        torch.save(ckpt, args.save_dir / "last.pt")
        # Save best checkpoint on unguided validation (after warmup, or anytime if no warmup)
        if (diag_w == 0.0 or args.diag_warmup_epochs == 0) and val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(ckpt, args.save_dir / "best.pt")

    (args.save_dir / "history.json").write_text(json.dumps(history, indent=2))
    print(f"Done. Best val_loss={best_val_loss:.4f} saved to {args.save_dir / 'best.pt'}")
    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
