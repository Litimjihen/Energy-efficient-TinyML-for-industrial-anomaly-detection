"""
Mean spectrograms with a shared dB reference, split by anomaly severity.

Two fixes over a naive mean-spectrogram comparison:

1. power_to_db(ref=np.max) normalizes each clip by ITS OWN maximum, so dB
   levels are not comparable across clips once averaged.
   -> Here a single GLOBAL reference (computed once on the sample) is used
   for all normal and abnormal clips.

2. The abnormal class is bimodal in RMS.
   -> Mean spectrograms are computed separately for the "low-RMS abnormal"
   (close to normal) and "high-RMS abnormal" subgroups instead of averaging
   everything together.
"""

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

from paths import DATA_DIR as DATA_ROOT
from paths import FIGURES_DIR

OUTPUT_DIR = FIGURES_DIR
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MACHINE_ID = "id_00"
CHANNEL = 0
N_FFT = 1024
HOP_LENGTH = 512
N_MELS = 64
N_CLIPS = 300  # clips PER CLASS, drawn at random (not the first files of the folder);
# large enough to recover the low-RMS subgroup even though it is
# only ~20% of the abnormal class
RANDOM_SEED = 42


def find_class_dir(root, machine_id: str, label: str):
    candidates = list(root.rglob(f"{machine_id}/{label}"))
    if not candidates:
        raise FileNotFoundError(f"No '{label}' folder found for {machine_id} under {root}.")
    return candidates[0]


def load_channel(wav_path, channel: int) -> tuple[np.ndarray, int]:
    data, sr = sf.read(str(wav_path))
    if data.ndim > 1:
        data = data[:, channel]
    return data.astype(np.float32), sr


def mel_power(signal: np.ndarray, sr: int) -> np.ndarray:
    """Return the RAW mel power (not yet in dB), so that a single global
    reference can be applied afterwards."""
    return librosa.feature.melspectrogram(
        y=signal, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
    )


def rms_mean(signal: np.ndarray) -> float:
    return float(
        np.mean(librosa.feature.rms(y=signal, frame_length=N_FFT, hop_length=HOP_LENGTH)[0])
    )


def main():
    rng = np.random.default_rng(RANDOM_SEED)

    normal_dir = find_class_dir(DATA_ROOT, MACHINE_ID, "normal")
    abnormal_dir = find_class_dir(DATA_ROOT, MACHINE_ID, "abnormal")

    all_normal = sorted(normal_dir.glob("*.wav"))
    all_abnormal = sorted(abnormal_dir.glob("*.wav"))

    # RANDOM draw (not the first N files) to avoid any bias from
    # alphabetical order / recording session numbering.
    normal_wavs = list(rng.choice(all_normal, size=min(N_CLIPS, len(all_normal)), replace=False))
    abnormal_wavs = list(
        rng.choice(all_abnormal, size=min(N_CLIPS, len(all_abnormal)), replace=False)
    )

    # Load clips, compute RMS and raw mel power
    normal_mels, normal_rms = [], []
    abnormal_mels, abnormal_rms = [], []
    min_frames = None
    sr_ref = None

    for wp in normal_wavs:
        sig, sr = load_channel(wp, CHANNEL)
        sr_ref = sr
        normal_rms.append(rms_mean(sig))
        m = mel_power(sig, sr)
        normal_mels.append(m)
        min_frames = m.shape[1] if min_frames is None else min(min_frames, m.shape[1])

    for wp in abnormal_wavs:
        sig, sr = load_channel(wp, CHANNEL)
        abnormal_rms.append(rms_mean(sig))
        m = mel_power(sig, sr)
        abnormal_mels.append(m)
        min_frames = min(min_frames, m.shape[1])

    normal_mels = [m[:, :min_frames] for m in normal_mels]
    abnormal_mels = [m[:, :min_frames] for m in abnormal_mels]
    abnormal_rms = np.array(abnormal_rms)

    # Fix 1: global dB reference (instead of a per-clip ref=np.max)
    global_ref = max(
        max(m.max() for m in normal_mels),
        max(m.max() for m in abnormal_mels),
    )
    print(f"[INFO] Global dB reference (max power over the sample): {global_ref:.6f}")

    def to_db(mel_power_arr):
        return librosa.power_to_db(mel_power_arr, ref=global_ref)

    mean_normal_db = to_db(np.mean(normal_mels, axis=0))

    # Fix 2: split abnormal clips into low / high RMS subgroups
    # Threshold: dip visible in the RMS histogram, ~0.008
    RMS_SPLIT_THRESHOLD = 0.008
    low_mask = abnormal_rms < RMS_SPLIT_THRESHOLD
    high_mask = ~low_mask

    n_low, n_high = low_mask.sum(), high_mask.sum()
    print(f"[INFO] Low-RMS abnormal subgroup  (< {RMS_SPLIT_THRESHOLD}) : n={n_low}")
    print(f"[INFO] High-RMS abnormal subgroup (>= {RMS_SPLIT_THRESHOLD}): n={n_high}")

    if n_low < 5 or n_high < 5:
        print(
            "[WARNING] One subgroup is too small for a reliable mean. "
            "Increase N_CLIPS or adjust RMS_SPLIT_THRESHOLD."
        )

    abnormal_low_mels = [m for m, low in zip(abnormal_mels, low_mask) if low]
    abnormal_high_mels = [m for m, high in zip(abnormal_mels, high_mask) if high]

    mean_abnormal_low_db = to_db(np.mean(abnormal_low_mels, axis=0)) if abnormal_low_mels else None
    mean_abnormal_high_db = (
        to_db(np.mean(abnormal_high_mels, axis=0)) if abnormal_high_mels else None
    )

    # Figure A: normal vs abnormal (low) vs abnormal (high) - SAME SCALE
    # (shared vmin/vmax, otherwise the colour comparison is misleading)
    all_db_values = [mean_normal_db]
    if mean_abnormal_low_db is not None:
        all_db_values.append(mean_abnormal_low_db)
    if mean_abnormal_high_db is not None:
        all_db_values.append(mean_abnormal_high_db)
    vmin = min(v.min() for v in all_db_values)
    vmax = max(v.max() for v in all_db_values)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    img0 = librosa.display.specshow(
        mean_normal_db,
        sr=sr_ref,
        hop_length=HOP_LENGTH,
        x_axis="time",
        y_axis="mel",
        fmax=2048,
        ax=axes[0],
        vmin=vmin,
        vmax=vmax,
    )
    axes[0].set_title(f"Normal (n={len(normal_wavs)})")
    fig.colorbar(img0, ax=axes[0], format="%+2.0f dB")

    if mean_abnormal_low_db is not None:
        img1 = librosa.display.specshow(
            mean_abnormal_low_db,
            sr=sr_ref,
            hop_length=HOP_LENGTH,
            x_axis="time",
            y_axis="mel",
            fmax=2048,
            ax=axes[1],
            vmin=vmin,
            vmax=vmax,
        )
        axes[1].set_title(f"Abnormal, low RMS (n={n_low})")
        fig.colorbar(img1, ax=axes[1], format="%+2.0f dB")

    if mean_abnormal_high_db is not None:
        img2 = librosa.display.specshow(
            mean_abnormal_high_db,
            sr=sr_ref,
            hop_length=HOP_LENGTH,
            x_axis="time",
            y_axis="mel",
            fmax=2048,
            ax=axes[2],
            vmin=vmin,
            vmax=vmax,
        )
        axes[2].set_title(f"Abnormal, high RMS (n={n_high})")
        fig.colorbar(img2, ax=axes[2], format="%+2.0f dB")

    fig.suptitle(
        f"MIMII fan_0dB {MACHINE_ID} channel {CHANNEL} - same dB scale, split by RMS severity"
    )
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "mean_spectrogram_severity_split.png", dpi=150)
    plt.close(fig)
    print(f"[OK] Figure A saved: {OUTPUT_DIR / 'mean_spectrogram_severity_split.png'}")

    # Figure B: actual difference (abnormal - normal), shared dB reference
    if mean_abnormal_high_db is not None:
        diff_high = mean_abnormal_high_db - mean_normal_db
        diff_low = (
            (mean_abnormal_low_db - mean_normal_db) if mean_abnormal_low_db is not None else None
        )

        n_diff_panels = 2 if diff_low is not None else 1
        fig2, axes2 = plt.subplots(1, n_diff_panels, figsize=(8 * n_diff_panels, 4.5))
        if n_diff_panels == 1:
            axes2 = [axes2]

        dmax = np.abs(diff_high).max()
        if diff_low is not None:
            dmax = max(dmax, np.abs(diff_low).max())

        img = librosa.display.specshow(
            diff_high,
            sr=sr_ref,
            hop_length=HOP_LENGTH,
            x_axis="time",
            y_axis="mel",
            fmax=2048,
            ax=axes2[0],
            cmap="coolwarm",
            vmin=-dmax,
            vmax=dmax,
        )
        axes2[0].set_title("Diff: abnormal high RMS - normal")
        fig2.colorbar(img, ax=axes2[0], format="%+2.0f dB")

        if diff_low is not None:
            img2b = librosa.display.specshow(
                diff_low,
                sr=sr_ref,
                hop_length=HOP_LENGTH,
                x_axis="time",
                y_axis="mel",
                fmax=2048,
                ax=axes2[1],
                cmap="coolwarm",
                vmin=-dmax,
                vmax=dmax,
            )
            axes2[1].set_title("Diff: abnormal low RMS - normal")
            fig2.colorbar(img2b, ax=axes2[1], format="%+2.0f dB")

        fig2.suptitle(
            f"MIMII fan_0dB {MACHINE_ID} channel {CHANNEL} - actual differences (shared dB reference)"
        )
        fig2.tight_layout()
        fig2.savefig(OUTPUT_DIR / "mean_spectrogram_diff_by_severity.png", dpi=150)
        plt.close(fig2)
        print(f"[OK] Figure B saved: {OUTPUT_DIR / 'mean_spectrogram_diff_by_severity.png'}")


if __name__ == "__main__":
    main()
