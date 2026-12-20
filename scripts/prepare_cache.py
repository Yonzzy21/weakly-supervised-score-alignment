"""Precompute cached QuartSet audio/score tensors and verify DataLoader batching."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch  # noqa: E402

from src.quartset_data import (  # noqa: E402
    DEFAULT_DATA_ROOT,
    build_feature_record,
    load_quartset_items,
    make_quartset_dataloaders,
    split_items_by_piece,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute QuartSet features and test DataLoaders.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--target-mode", choices=("chroma", "pianoroll"), default="chroma")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0, help="If >0, only process the first N items.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    items = load_quartset_items(args.data_root,dedup_dataset=True)
    splits = split_items_by_piece(items)
    print(
        f"Loaded {len(items)} items -> splits: "
        + ", ".join(f"{k}={len(v)}" for k, v in splits.items())
    )

    cache_dir = args.data_root / "cache" / args.target_mode
    cache_dir.mkdir(parents=True, exist_ok=True)
    to_process = items[: args.limit] if args.limit > 0 else items

    n_lengths = []
    m_lengths = []
    for idx, item in enumerate(to_process, start=1):
        out_path = cache_dir / f"{item.item_id}.pt"
        if out_path.is_file() and not args.overwrite:
            record = torch.load(out_path, map_location="cpu", weights_only=False)
        else:
            record = build_feature_record(item, target_mode=args.target_mode)
            torch.save(record, out_path)
        n_lengths.append(int(record["audio_feats"].shape[0]))
        m_lengths.append(int(record["score_target"].shape[0]))
        if idx % 50 == 0 or idx == len(to_process):
            print(f"Processed {idx}/{len(to_process)} (last={item.item_id})")

    print(
        f"Audio frames N: min={min(n_lengths)}, max={max(n_lengths)} | "
        f"Score frames M: min={min(m_lengths)}, max={max(m_lengths)}"
    )

    if args.limit == 0:
        loaders = make_quartset_dataloaders(
            data_root=args.data_root,
            cache_dir=cache_dir,
            batch_size=args.batch_size,
            num_workers=0,
            target_mode=args.target_mode,
        )
        batch = next(iter(loaders["train"]))
        print(
            "Sample train batch:",
            "audio_feats=", tuple(batch["audio_feats"].shape),
            "score_target=", tuple(batch["score_target"].shape),
            "list_N=", batch["list_N"].tolist(),
            "list_M=", batch["list_M"].tolist(),
        )


if __name__ == "__main__":
    main()
