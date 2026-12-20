"""QuartSet dataset, preprocessing, caching, and DataLoader utilities for dDTW."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import librosa
import numpy as np
import torch
from music21 import chord, converter
from torch.utils.data import DataLoader, Dataset

try:
    import soundfile as sf
except ImportError:  # pragma: no cover - fallback when soundfile is absent
    sf = None
    from scipy.io import wavfile as scipy_wavfile


TargetMode = Literal["chroma", "pianoroll"]

DEFAULT_DATA_ROOT = Path("/scratch/yd3245/projects/DeepLearning/FinalProject/data")
DEFAULT_SAMPLE_RATE = 22050
DEFAULT_HOP_LENGTH = 512
DEFAULT_FMIN_NOTE = "C2"
DEFAULT_BINS_PER_OCTAVE = 48
DEFAULT_NUM_OCTAVES = 6
DEFAULT_N_CQT_BINS = DEFAULT_BINS_PER_OCTAVE * DEFAULT_NUM_OCTAVES  # 288 (C2..B7)
DEFAULT_QUARTERS_PER_FRAME = 0.25
PIANO_MIN_MIDI = 36  # C2
PIANO_MAX_MIDI = 105  # A7
NUM_PIANO_KEYS = PIANO_MAX_MIDI - PIANO_MIN_MIDI + 1  # 


@dataclass(frozen=True)
class QuartSetItem:
    """Metadata and file paths for one QuartSet excerpt."""

    item_id: str
    piece_key: Tuple[str, str, str, str]
    duration_sec: float
    wav_path: Path
    krn_path: Path


def load_quartset_items(
    data_root: Path | str = DEFAULT_DATA_ROOT,
    dedup_dataset: bool = False,
) -> List[QuartSetItem]:
    """Load QuartSet metadata rows and resolve matching WAV/KRN paths.

    When ``dedup_dataset=True``, reads ``quartset-metadata-audited.csv`` and keeps
    only rows with ``audit_status == 'unique'`` (removing 22 duplicate pairs and 1
    mispaired WAV clip while preserving exact movement-level splits).
    """
    root = Path(data_root)
    if dedup_dataset:
        metadata_path = root / "quartset-metadata-audited.csv"
        if not metadata_path.is_file():
            raise FileNotFoundError(f"dedup_dataset=True requires {metadata_path}")
    else:
        metadata_path = root / "quartset-metadata.csv"
    wav_dir = root / "QuartSet" / "wav"
    krn_dir = root / "QuartSet" / "krn"

    items: List[QuartSetItem] = []
    with open(metadata_path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if dedup_dataset and row.get("audit_status", "").strip() != "unique":
                continue
            item_id = row["ID"].strip()
            wav_path = wav_dir / f"{item_id}.wav"
            krn_path = krn_dir / f"{item_id}.krn"
            if not wav_path.is_file() or not krn_path.is_file():
                continue
            piece_key = (
                row["Composer"].strip(),
                row["Composition"].strip(),
                row["Movement"].strip(),
                row["Catalog No."].strip(),
            )
            items.append(
                QuartSetItem(
                    item_id=item_id,
                    piece_key=piece_key,
                    duration_sec=float(row["Duration (s)"]),
                    wav_path=wav_path,
                    krn_path=krn_path,
                )
            )
    return items


def split_items_by_piece(
    items: Sequence[QuartSetItem],
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    seed: int = 42,
) -> Dict[str, List[QuartSetItem]]:
    """Split QuartSet items by movement/composition so performances do not leak across splits."""
    by_piece: Dict[Tuple[str, str, str, str], List[QuartSetItem]] = {}
    for item in items:
        by_piece.setdefault(item.piece_key, []).append(item)

    piece_keys = sorted(by_piece.keys())
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(piece_keys))
    shuffled_keys = [piece_keys[i] for i in perm]

    n_pieces = len(shuffled_keys)
    n_train = max(1, int(round(train_frac * n_pieces)))
    n_val = max(1, int(round(val_frac * n_pieces)))
    if n_train + n_val >= n_pieces:
        n_val = max(1, (n_pieces - n_train) // 2)

    split_keys = {
        "train": set(shuffled_keys[:n_train]),
        "val": set(shuffled_keys[n_train : n_train + n_val]),
        "test": set(shuffled_keys[n_train + n_val :]),
    }
    return {
        split: [item for item in items if item.piece_key in keys]
        for split, keys in split_keys.items()
    }


def _read_mono_audio(wav_path: Path, target_sr: int) -> np.ndarray:
    """Load a WAV file as mono float32 resampled to target_sr."""
    if sf is not None:
        audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
        mono = audio.mean(axis=1)
    else:
        sr, audio = scipy_wavfile.read(str(wav_path))
        if np.issubdtype(audio.dtype, np.integer):
            scale = float(np.iinfo(audio.dtype).max)
            audio = audio.astype(np.float32) / scale
        else:
            audio = audio.astype(np.float32)
        mono = audio.mean(axis=1) if audio.ndim == 2 else audio

    if sr != target_sr:
        mono = librosa.resample(mono, orig_sr=sr, target_sr=target_sr)
    return mono.astype(np.float32, copy=False)


def extract_audio_features(
    wav_path: Path | str,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    hop_length: int = DEFAULT_HOP_LENGTH,
    n_bins: int = DEFAULT_N_CQT_BINS,
    bins_per_octave: int = DEFAULT_BINS_PER_OCTAVE,
    fmin_note: str = DEFAULT_FMIN_NOTE,
) -> torch.Tensor:
    """Extract normalized log-CQT features of shape (N_frames, n_bins)."""
    mono = _read_mono_audio(Path(wav_path), target_sr=sample_rate)
    cqt = np.abs(
        librosa.cqt(
            mono,
            sr=sample_rate,
            hop_length=hop_length,
            fmin=librosa.note_to_hz(fmin_note),
            n_bins=n_bins,
            bins_per_octave=bins_per_octave,
        )
    )
    log_cqt = np.log1p(cqt).T.astype(np.float32)  # (N, n_bins)
    mean = log_cqt.mean(axis=0, keepdims=True)
    std = np.maximum(log_cqt.std(axis=0, keepdims=True), 1e-5)
    norm_cqt = (log_cqt - mean) / std
    return torch.from_numpy(norm_cqt)


def parse_kern_score(
    krn_path: Path | str,
    quarters_per_frame: float = DEFAULT_QUARTERS_PER_FRAME,
    target_mode: TargetMode = "chroma",
) -> Tuple[torch.Tensor, torch.Tensor, List[Tuple[int, int, int]]]:
    """Parse a Humdrum .krn score into frame targets and measure frame spans.

    Returns
    -------
    binary_target : torch.Tensor
        Binary multi-hot matrix of shape ``(M, D)`` in ``{0.0, 1.0}`` for BCE/dDTW.
    count_target : torch.Tensor
        Voice-count matrix of shape ``(M, D)`` (useful for cosine/MSE baselines).
    measure_bounds : list of (measure_number, start_frame, end_frame)
        Score-frame span for each measure in the score.
    """
    score_obj = converter.parse(str(krn_path))
    score_length = float(score_obj.duration.quarterLength)
    n_score_frames = max(1, int(np.ceil(score_length / quarters_per_frame)))
    dim = 12 if target_mode == "chroma" else NUM_PIANO_KEYS
    counts = np.zeros((n_score_frames, dim), dtype=np.float32)

    for event in score_obj.flatten().notes:
        start = float(event.offset)
        end = start + float(event.duration.quarterLength)
        pitches = event.pitches if isinstance(event, chord.Chord) else [event.pitch]
        first = max(0, min(n_score_frames - 1, int(np.floor(start / quarters_per_frame))))
        last = max(first + 1, min(n_score_frames, int(np.ceil(end / quarters_per_frame))))
        for pitch in pitches:
            if target_mode == "chroma":
                idx = pitch.pitchClass
            else:
                idx = int(pitch.midi) - PIANO_MIN_MIDI
                if idx < 0 or idx >= NUM_PIANO_KEYS:
                    continue
            counts[first:last, idx] += 1.0

    measure_bounds: List[Tuple[int, int, int]] = []
    if score_obj.parts:
        for measure in score_obj.parts[0].getElementsByClass("Measure"):
            m_start = float(measure.offset)
            m_end = m_start + float(measure.barDuration.quarterLength if measure.barDuration else measure.duration.quarterLength)
            f_start = max(0, min(n_score_frames - 1, int(np.floor(m_start / quarters_per_frame))))
            f_end = max(f_start + 1, min(n_score_frames, int(np.ceil(m_end / quarters_per_frame))))
            prev_num = measure_bounds[-1][0] if measure_bounds else 0
            if isinstance(measure.number, int) and (measure.number > 0 or not measure_bounds):
                m_num = measure.number
            else:
                m_num = prev_num + 1
            measure_bounds.append((m_num, f_start, f_end))

    binary = (counts > 0).astype(np.float32)
    return torch.from_numpy(binary), torch.from_numpy(counts), measure_bounds


def build_feature_record(
    item: QuartSetItem,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    hop_length: int = DEFAULT_HOP_LENGTH,
    n_bins: int = DEFAULT_N_CQT_BINS,
    bins_per_octave: int = DEFAULT_BINS_PER_OCTAVE,
    fmin_note: str = DEFAULT_FMIN_NOTE,
    quarters_per_frame: float = DEFAULT_QUARTERS_PER_FRAME,
    target_mode: TargetMode = "chroma",
) -> Dict[str, object]:
    """Extract aligned audio/score tensors and metadata for one QuartSet item."""
    audio_feats = extract_audio_features(
        item.wav_path,
        sample_rate=sample_rate,
        hop_length=hop_length,
        n_bins=n_bins,
        bins_per_octave=bins_per_octave,
        fmin_note=fmin_note,
    )
    binary_target, count_target, measure_bounds = parse_kern_score(
        item.krn_path,
        quarters_per_frame=quarters_per_frame,
        target_mode=target_mode,
    )
    return {
        "item_id": item.item_id,
        "audio_feats": audio_feats,
        "score_target": binary_target,
        "score_counts": count_target,
        "measure_bounds": measure_bounds,
        "duration_sec": item.duration_sec,
        "sample_rate": sample_rate,
        "hop_length": hop_length,
        "quarters_per_frame": quarters_per_frame,
        "target_mode": target_mode,
    }


class QuartSetAlignmentDataset(Dataset):
    """PyTorch Dataset returning variable-length (audio_feats, score_target) pairs."""

    def __init__(
        self,
        items: Sequence[QuartSetItem],
        cache_dir: Optional[Path | str] = None,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        hop_length: int = DEFAULT_HOP_LENGTH,
        n_bins: int = DEFAULT_N_CQT_BINS,
        bins_per_octave: int = DEFAULT_BINS_PER_OCTAVE,
        fmin_note: str = DEFAULT_FMIN_NOTE,
        quarters_per_frame: float = DEFAULT_QUARTERS_PER_FRAME,
        target_mode: TargetMode = "chroma",
    ) -> None:
        self.items = list(items)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.n_bins = n_bins
        self.bins_per_octave = bins_per_octave
        self.fmin_note = fmin_note
        self.quarters_per_frame = quarters_per_frame
        self.target_mode = target_mode

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> Dict[str, object]:
        item = self.items[index]
        if self.cache_dir is not None:
            cache_path = self.cache_dir / f"{item.item_id}.pt"
            if cache_path.is_file():
                return torch.load(cache_path, map_location="cpu", weights_only=False)

        record = build_feature_record(
            item,
            sample_rate=self.sample_rate,
            hop_length=self.hop_length,
            n_bins=self.n_bins,
            bins_per_octave=self.bins_per_octave,
            fmin_note=self.fmin_note,
            quarters_per_frame=self.quarters_per_frame,
            target_mode=self.target_mode,
        )
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            torch.save(record, self.cache_dir / f"{item.item_id}.pt")
        return record


def collate_alignment_batch(batch: Sequence[Dict[str, object]]) -> Dict[str, object]:
    """Pad variable-length audio and score sequences into a dDTW-ready batch."""
    batch_size = len(batch)
    audio_lengths = [int(sample["audio_feats"].shape[0]) for sample in batch]
    score_lengths = [int(sample["score_target"].shape[0]) for sample in batch]

    max_n = max(audio_lengths)
    max_m = max(score_lengths)
    feat_dim = int(batch[0]["audio_feats"].shape[1])
    target_dim = int(batch[0]["score_target"].shape[1])

    audio_padded = torch.zeros((batch_size, max_n, feat_dim), dtype=torch.float32)
    score_padded = torch.zeros((batch_size, max_m, target_dim), dtype=torch.float32)

    for idx, sample in enumerate(batch):
        n_len = audio_lengths[idx]
        m_len = score_lengths[idx]
        audio_padded[idx, :n_len] = sample["audio_feats"]
        score_padded[idx, :m_len] = sample["score_target"]

    return {
        "item_ids": [str(sample["item_id"]) for sample in batch],
        "audio_feats": audio_padded,
        "score_target": score_padded,
        "list_N": torch.tensor(audio_lengths, dtype=torch.int32),
        "list_M": torch.tensor(score_lengths, dtype=torch.int32),
        "measure_bounds": [sample["measure_bounds"] for sample in batch],
    }


def make_quartset_dataloaders(
    data_root: Path | str = DEFAULT_DATA_ROOT,
    cache_dir: Optional[Path | str] = None,
    batch_size: int = 8,
    num_workers: int = 2,
    target_mode: TargetMode = "chroma",
    seed: int = 42,
    dedup_dataset: bool = False,
) -> Dict[str, DataLoader]:
    """Create piece-grouped train/val/test DataLoaders for QuartSet."""
    items = load_quartset_items(data_root, dedup_dataset=dedup_dataset)
    splits = split_items_by_piece(items, seed=seed)
    resolved_cache = (
        Path(cache_dir)
        if cache_dir is not None
        else Path(data_root) / "cache" / target_mode
    )

    loaders: Dict[str, DataLoader] = {}
    for split_name, split_items in splits.items():
        dataset = QuartSetAlignmentDataset(
            split_items,
            cache_dir=resolved_cache,
            target_mode=target_mode,
        )
        loaders[split_name] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split_name == "train"),
            num_workers=num_workers,
            collate_fn=collate_alignment_batch,
            pin_memory=torch.cuda.is_available(),
        )
    return loaders
