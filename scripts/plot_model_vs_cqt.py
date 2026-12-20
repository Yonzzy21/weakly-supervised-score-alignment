import sys
from pathlib import Path

import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch

PROJ = Path("/scratch/yd3245/projects/DeepLearning/FinalProject")
sys.path.insert(0, str(PROJ))

from model import ResNetAligner
from src.quartset_data import (
    DEFAULT_BINS_PER_OCTAVE,
    DEFAULT_FMIN_NOTE,
    DEFAULT_HOP_LENGTH,
    DEFAULT_N_CQT_BINS,
    DEFAULT_NUM_OCTAVES,
    DEFAULT_SAMPLE_RATE,
)

PITCH_CLASSES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def plot_clip(item_id: str, net: ResNetAligner, out_path: Path, title_extra: str = "") -> None:
    rec = torch.load(PROJ / "data" / "cache" / "chroma" / f"{item_id}.pt", map_location="cpu", weights_only=False)
    score_target = rec["score_target"].numpy()  # (M, 12)

    wav_path = PROJ / "data" / "QuartSet" / "wav" / f"{item_id}.wav"
    audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    if sr != DEFAULT_SAMPLE_RATE:
        mono = librosa.resample(mono, orig_sr=sr, target_sr=DEFAULT_SAMPLE_RATE)

    cqt = np.abs(
        librosa.cqt(
            mono,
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
    audio_feats = torch.from_numpy((log_cqt - mean) / std)  # (N, 288)

    with torch.no_grad():
        probs_model, len_model = net(audio_feats.unsqueeze(0))
    n_out = int(len_model[0])
    model_chroma = probs_model[0, :n_out].numpy()  # (N', 12)

    chroma = librosa.feature.chroma_cqt(
        y=mono,
        sr=DEFAULT_SAMPLE_RATE,
        hop_length=DEFAULT_HOP_LENGTH,
        fmin=librosa.note_to_hz(DEFAULT_FMIN_NOTE),
        n_octaves=DEFAULT_NUM_OCTAVES,
        bins_per_octave=DEFAULT_BINS_PER_OCTAVE,
        n_chroma=12,
    ).T.astype(np.float32)
    t_c = torch.from_numpy(chroma).unsqueeze(0)
    if t_c.shape[1] % 2 == 1:
        t_c = torch.cat([t_c, t_c[:, -1:, :]], dim=1)
    cqt_chroma = t_c.view(1, t_c.shape[1] // 2, 2, 12).mean(dim=2)[0, :n_out].numpy()

    dur_s = len(mono) / DEFAULT_SAMPLE_RATE

    fig, axes = plt.subplots(4, 1, figsize=(13, 9.5), gridspec_kw={"height_ratios": [1.3, 1.0, 1.0, 1.0]})
    fig.suptitle(f"Excerpt {item_id} {title_extra} (duration {dur_s:.1f}s)", fontsize=13, fontweight="bold")

    # 1. Input Log-CQT (z-scored)
    im0 = axes[0].imshow(
        audio_feats.numpy().T,
        origin="lower",
        aspect="auto",
        cmap="magma",
        vmin=-1.5,
        vmax=2.5,
        extent=[0, dur_s, 0, audio_feats.shape[1]],
    )
    axes[0].set_title("1. Input: Z-Scored Log-CQT (288 bins, C2-B7)", fontsize=10.5, loc="left")
    axes[0].set_yticks([0, 48, 96, 144, 192, 240])
    axes[0].set_yticklabels(["C2", "C3", "C4", "C5", "C6", "C7"])
    fig.colorbar(im0, ax=axes[0], pad=0.01)

    # 2. DSP librosa chroma_cqt
    im1 = axes[1].imshow(
        cqt_chroma.T,
        origin="lower",
        aspect="auto",
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        extent=[0, dur_s, -0.5, 11.5],
    )
    axes[1].set_title("2. Baseline: librosa.feature.chroma_cqt (linear CQT -> 12 pitch classes)", fontsize=10.5, loc="left")
    axes[1].set_yticks(range(12))
    axes[1].set_yticklabels(PITCH_CLASSES, fontsize=8)
    fig.colorbar(im1, ax=axes[1], pad=0.01)

    # 3. Trained ResNetAligner output
    im2 = axes[2].imshow(
        model_chroma.T,
        origin="lower",
        aspect="auto",
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        extent=[0, dur_s, -0.5, 11.5],
    )
    axes[2].set_title("3. Trained ResNetAligner Output f_theta(X) (12 pitch classes, sigmoid)", fontsize=10.5, loc="left")
    axes[2].set_yticks(range(12))
    axes[2].set_yticklabels(PITCH_CLASSES, fontsize=8)
    fig.colorbar(im2, ax=axes[2], pad=0.01)

    # 4. Target .krn score chroma (symbolic grid)
    im3 = axes[3].imshow(
        score_target.T,
        origin="lower",
        aspect="auto",
        cmap="Greys",
        vmin=0.0,
        vmax=1.0,
    )
    axes[3].set_title("4. Ground-Truth Symbolic Score (.krn) on 16th-note Grid (M frames, unaligned tempo)", fontsize=10.5, loc="left")
    axes[3].set_yticks(range(12))
    axes[3].set_yticklabels(PITCH_CLASSES, fontsize=8)
    axes[3].set_xlabel("Score Frame Index (0.25 quarter-beats)")
    fig.colorbar(im3, ax=axes[3], pad=0.01)

    axes[2].set_xlabel("Audio Time (s)")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved {out_path}")


def main() -> None:
    ckpt = torch.load(PROJ / "checkpoints" / "resnet_local_dedup" / "best.pt", map_location="cpu", weights_only=False)
    net = ResNetAligner(**ckpt["model_kwargs"])
    net.load_state_dict(ckpt["model_state"])
    net.eval()

    plot_clip("2383-0", net, PROJ / "results" / "compare_model_vs_cqt_2383_0.png", "(ResNet IoU=0.93 vs CQT IoU=0.00)")
    plot_clip("2105-7", net, PROJ / "results" / "compare_model_vs_cqt_2105_7.png", "(ResNet IoU=0.92 vs CQT IoU=0.00)")


if __name__ == "__main__":
    main()
