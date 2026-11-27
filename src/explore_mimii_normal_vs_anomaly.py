"""
First look at MIMII: normal vs abnormal.
Subset: fan, 0 dB SNR, id_00, channel 0.

Writes 3 figures to figures/:
  1. waveform_comparison.png    -> normal vs abnormal waveforms
  2. spectrogram_comparison.png -> normal vs abnormal log-mel spectrograms
                                   (single clip each, per-clip dB reference)
  3. rms_distribution.png       -> mean-RMS distribution, normal vs abnormal
"""

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

from paths import DATA_DIR as DATA_ROOT
from paths import FIGURES_DIR

MACHINE_ID = "id_00"
CHANNEL = 0  # channel 0 of the 8-microphone array (multi-channel wav files)

OUTPUT_DIR = FIGURES_DIR
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Log-mel parameters - Purohit et al. 2019 (DCASE / MIMII)
N_FFT = 1024
HOP_LENGTH = 512
N_MELS = 64

N_SAMPLES_FOR_RMS = 200  # number of clips used for the RMS distribution


def find_class_dir(root, machine_id: str, label: str):
    """
    Find the 'normal' or 'abnormal' folder under root, tolerant to MIMII
    layout variants (e.g. root/fan/id_00/normal or root/0dB/fan/id_00/normal).
    """
    candidates = list(root.rglob(f"{machine_id}/{label}"))
    if not candidates:
        raise FileNotFoundError(
            f"No '{label}' folder found for {machine_id} under {root}. "
            f"Check the extracted dataset layout."
        )
    return candidates[0]


def load_channel(wav_path, channel: int) -> tuple[np.ndarray, int]:
    """Load a multi-channel wav file and keep a single channel."""
    data, sr = sf.read(str(wav_path))
    if data.ndim > 1:
        if channel >= data.shape[1]:
            raise ValueError(f"Channel {channel} not present in {wav_path} (shape={data.shape})")
        data = data[:, channel]
    return data.astype(np.float32), sr


def log_mel_spectrogram(signal: np.ndarray, sr: int) -> np.ndarray:
    mel = librosa.feature.melspectrogram(
        y=signal, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
    )
    return librosa.power_to_db(mel, ref=np.max)


def rms_series(signal: np.ndarray) -> np.ndarray:
    return librosa.feature.rms(y=signal, frame_length=N_FFT, hop_length=HOP_LENGTH)[0]


def pick_one_wav(class_dir):
    wavs = sorted(class_dir.glob("*.wav"))
    if not wavs:
        raise FileNotFoundError(f"No .wav file found in {class_dir}")
    return wavs[0]


def main():
    normal_dir = find_class_dir(DATA_ROOT, MACHINE_ID, "normal")
    abnormal_dir = find_class_dir(DATA_ROOT, MACHINE_ID, "abnormal")
    print(f"[INFO] normal_dir   = {normal_dir}")
    print(f"[INFO] abnormal_dir = {abnormal_dir}")

    normal_wav = pick_one_wav(normal_dir)
    abnormal_wav = pick_one_wav(abnormal_dir)

    sig_n, sr_n = load_channel(normal_wav, CHANNEL)
    sig_a, sr_a = load_channel(abnormal_wav, CHANNEL)
    assert sr_n == sr_a, "Different sample rates for normal and abnormal - check the dataset"
    sr = sr_n

    # Figure 1: waveform comparison
    fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    t_n = np.arange(len(sig_n)) / sr
    t_a = np.arange(len(sig_a)) / sr
    axes[0].plot(t_n, sig_n, linewidth=0.5, color="#1D9E75")
    axes[0].set_title(f"Normal - {normal_wav.name}")
    axes[0].set_ylabel("Amplitude")
    axes[1].plot(t_a, sig_a, linewidth=0.5, color="#E24B4A")
    axes[1].set_title(f"Abnormal - {abnormal_wav.name}")
    axes[1].set_ylabel("Amplitude")
    axes[1].set_xlabel("Time (s)")
    fig.suptitle(f"MIMII fan_0dB {MACHINE_ID} channel {CHANNEL} - Waveform comparison")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "waveform_comparison.png", dpi=150)
    plt.close(fig)

    # Figure 2: log-mel spectrogram comparison
    mel_n = log_mel_spectrogram(sig_n, sr)
    mel_a = log_mel_spectrogram(sig_a, sr)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    img0 = librosa.display.specshow(
        mel_n, sr=sr, hop_length=HOP_LENGTH, x_axis="time", y_axis="mel", ax=axes[0]
    )
    axes[0].set_title("Normal - log-mel spectrogram")
    fig.colorbar(img0, ax=axes[0], format="%+2.0f dB")

    img1 = librosa.display.specshow(
        mel_a, sr=sr, hop_length=HOP_LENGTH, x_axis="time", y_axis="mel", ax=axes[1]
    )
    axes[1].set_title("Abnormal - log-mel spectrogram")
    fig.colorbar(img1, ax=axes[1], format="%+2.0f dB")

    fig.suptitle(
        f"MIMII fan_0dB {MACHINE_ID} channel {CHANNEL} "
        f"(n_fft={N_FFT}, hop={HOP_LENGTH}, n_mels={N_MELS})"
    )
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "spectrogram_comparison.png", dpi=150)
    plt.close(fig)

    # Figure 3: RMS distribution over N_SAMPLES_FOR_RMS clips per class
    normal_wavs = sorted(normal_dir.glob("*.wav"))[:N_SAMPLES_FOR_RMS]
    abnormal_wavs = sorted(abnormal_dir.glob("*.wav"))[:N_SAMPLES_FOR_RMS]

    rms_normal_means = []
    for wp in normal_wavs:
        sig, _ = load_channel(wp, CHANNEL)
        rms_normal_means.append(float(np.mean(rms_series(sig))))

    rms_abnormal_means = []
    for wp in abnormal_wavs:
        sig, _ = load_channel(wp, CHANNEL)
        rms_abnormal_means.append(float(np.mean(rms_series(sig))))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(
        rms_normal_means,
        bins=30,
        alpha=0.6,
        label=f"Normal (n={len(rms_normal_means)})",
        color="#1D9E75",
    )
    ax.hist(
        rms_abnormal_means,
        bins=30,
        alpha=0.6,
        label=f"Abnormal (n={len(rms_abnormal_means)})",
        color="#E24B4A",
    )
    ax.set_xlabel("Mean RMS per clip")
    ax.set_ylabel("Count")
    ax.set_title(f"RMS distribution - fan_0dB {MACHINE_ID} channel {CHANNEL}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "rms_distribution.png", dpi=150)
    plt.close(fig)

    print(f"[OK] Figures saved to {OUTPUT_DIR}")
    print("  - waveform_comparison.png")
    print("  - spectrogram_comparison.png")
    print("  - rms_distribution.png")
    print(
        f"[INFO] RMS normal   : mean={np.mean(rms_normal_means):.5f}  std={np.std(rms_normal_means):.5f}"
    )
    print(
        f"[INFO] RMS abnormal : mean={np.mean(rms_abnormal_means):.5f}  std={np.std(rms_abnormal_means):.5f}"
    )


if __name__ == "__main__":
    main()
