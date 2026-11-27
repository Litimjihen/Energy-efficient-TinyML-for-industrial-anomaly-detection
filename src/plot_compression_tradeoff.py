"""Plot F1-B vs model size for all compression variants (results/compression_id06.csv)."""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

from paths import ROOT

rows = list(csv.DictReader(open(ROOT / "results" / "compression_id06.csv")))
lab = {
    "baseline_autoencoder_fp32": "baseline",
    "baseline_autoencoder_int8_full": "baseline",
    "pruned50_structured": "pruned 50%",
    "pruned50_int8_full": "pruned 50%",
    "pruned70_structured": "pruned 70%",
    "pruned70_int8_full": "pruned 70%",
    "kd38": "KD (w=38)",
    "kd38_int8_full": "KD (w=38)",
    "scratch38": "scratch (w=38)",
}
C = {"fp32": "#2a78d6", "int8": "#eb6834"}
ink = "#0b0b0b"
ink2 = "#52514e"
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": "#c9c8c3",
        "axes.labelcolor": ink2,
        "xtick.color": ink2,
        "ytick.color": ink2,
    }
)
fig, ax = plt.subplots(figsize=(8.5, 5), facecolor="#fcfcfb")
ax.set_facecolor("#fcfcfb")
ax.axhline(0.8632, color=ink2, lw=1, ls="--")
ax.text(
    75,
    0.8640,
    "constraint: F1-B ≥ 0.8632 (−5 % vs baseline)",
    ha="left",
    va="bottom",
    color=ink2,
    fontsize=9,
)
for p, m in [("fp32", "o"), ("int8", "s")]:
    rs = [r for r in rows if r["precision"] == p]
    ax.scatter(
        [int(r["tflite_bytes"]) / 1024 for r in rs],
        [float(r["f1_b"]) for r in rs],
        s=70,
        c=C[p],
        marker=m,
        edgecolors="#fcfcfb",
        linewidths=2,
        label=p.upper(),
        zorder=3,
    )
off = {
    "kd38": (8, 2),
    "pruned70_structured": (8, -9),
    "kd38_int8_full": (8, 1),
    "pruned70_int8_full": (8, -12),
}
for r in rows:
    dx, dy = off.get(r["model"], (8, 4))
    ax.annotate(
        lab[r["model"]],
        (int(r["tflite_bytes"]) / 1024, float(r["f1_b"])),
        xytext=(dx, dy),
        textcoords="offset points",
        fontsize=8.5,
        color=ink,
    )
ax.set_xscale("log")
ax.set_xlim(70, 1500)
ax.xaxis.set_major_locator(FixedLocator([100, 300, 1000]))
ax.xaxis.set_major_formatter(FixedFormatter(["100", "300", "1000"]))
ax.xaxis.set_minor_locator(NullLocator())
ax.set_xlabel("Model size (TFLite file, KB, log scale)")
ax.set_ylabel("F1-B (best threshold, test set)")
ax.set_ylim(0.85, 0.925)
ax.grid(axis="y", color="#e8e7e3", lw=0.8)
ax.set_axisbelow(True)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
ax.set_title("Compression variants, MIMII fan id_06 (0 dB)", loc="left", color=ink, fontsize=12)
ax.legend(frameon=False, loc="center right", title="Precision", title_fontsize=9)
fig.tight_layout()
fig.savefig(ROOT / "figures" / "id_06" / "compression_tradeoff.png", dpi=150)
