# TinyML anomaly detection: compressing an autoencoder for a Cortex-M4

Unsupervised acoustic anomaly detection on industrial fans (MIMII dataset),
then compression of the model — structured pruning, knowledge distillation and
INT8 post-training quantization — so it fits a constrained microcontroller
(STM32L4R5ZI, ARM Cortex-M4F, NUCLEO-L4R5ZI-P board).

Master's final-year project (PFE) on TinyML model compression.

*Memory figures in this repository come from ST Edge AI Core static analysis and
detection metrics from the TFLite interpreter. On-device energy and latency
measurement is specified and is the next step — see [Future work](#future-work).*

## Why an autoencoder

Not every failure mode is known when the system is designed, so the model is
trained on normal sounds only and flags anything it reconstructs badly. Anomaly
labels are used for evaluation only.

Because the capacity being compressed is the same capacity that detects
anomalies, every compressed variant has to earn its size reduction: the
acceptance rule is **F1-B ≥ 0.95 × F1-B(baseline)** — at most 5 % relative
loss. For `id_06` that floor is 0.8632, and it was fixed before the
compression experiments were run.

## Pipeline

```
MIMII .wav ──► log-mel (128 mels × 5 frames = 640-dim vectors)
           ──► dense autoencoder 640→128×4→8→128×4→640 (269,992 params)
           ──► per-clip anomaly score = mean reconstruction error
           ──► compression: structured pruning · knowledge distillation · INT8
           ──► TFLite ──► ST Edge AI Core / X-CUBE-AI ──► STM32L4R5ZI
```

## What each compression technique trades

The three techniques do not act on the same resource, and a single
"compression ratio" hides that. Measured on `id_06`, against the FP32
baseline:

| Technique | Storage | Working memory (RAM) | Parameters | F1-B vs baseline |
|---|---|---|---|---|
| INT8 post-training quantization | ÷3.7 | **×1.43 — goes up** | unchanged | −0.0004 |
| Structured pruning, 50 % | ÷2.4 | ≈ unchanged | ÷2.4 | **+0.0073** |
| Structured pruning, 70 % | ÷4.4 | ≈ unchanged | ÷4.5 | −0.0114 |
| Knowledge distillation (w=38) | ÷4.3 | ×0.96 | ÷4.5 | −0.0080 |
| Pruning 70 % **+** INT8 | ÷11.7 | goes up | ÷4.5 | −0.0103 |
| Distillation **+** INT8 | **÷13.7** | ×1.39 | ÷4.5 | −0.0091 |

Storage ratios are ST Edge AI Core Flash where the variant was analysed for the
target and TFLite file size otherwise; RAM ratios are ST Edge AI Core.

Three things fall out of this:

- **Quantization buys Flash and spends RAM.** Weights drop to one byte, but
  integer inference accumulates in int32 before requantizing, and those
  intermediates need their own buffers — activations go 3,072 B → 7,424 B. On a
  part where RAM is the binding constraint, INT8 is the wrong lever.
- **Pruning is the only technique here that reduces the operation count**, and
  at 50 % it scores *better* than the model it came from: the baseline is
  over-parameterized for this machine.
- **Distillation and training from scratch land in the same place.** Pruning to
  70 %, distilling, and training a 38-wide network directly all produce the
  same `640→38×4→8→38×4→640` architecture with comparable scores (F1-B 0.8972 /
  0.9006 / 0.9152). Where the target size is already known, the cheapest of the
  three is not the worst choice.

Every variant stays inside the 5 % budget. The two levers compose: pruning or
distilling first, then quantizing, gives 13.7× less Flash than the baseline.

![Compression trade-off](figures/id_06/compression_tradeoff.png)

## All variants (`id_06`)

Same code path for every row (`python src/compute_f1a.py id_06`, TFLite
interpreter). Raw data: [`results/compression_id06.csv`](results/compression_id06.csv).

| Variant | Params | TFLite | ST Flash | ST RAM | AUC | F1-A | F1-B |
|---|---|---|---|---|---|---|---|
| Baseline FP32 | 269,992 | 1,045 KB | 1,076,204 B | 8,356 B | 0.9457 | 0.8416 | 0.9086 |
| Baseline INT8 | 269,992 | 311 KB | 291,007 B | 11,920 B | 0.9439 | 0.8392 | 0.9082 |
| Pruned 50 % FP32 | 110,760 | 431 KB | – | – | 0.9542 | 0.8567 | 0.9159 |
| Pruned 50 % INT8 | 110,760 | 144 KB | – | – | 0.9493 | 0.8530 | 0.9147 |
| Pruned 70 % FP32 | 60,112 | 236 KB | – | – | 0.9519 | 0.8609 | 0.8972 |
| Pruned 70 % INT8 | 60,112 | 89 KB | – | – | 0.9502 | 0.8596 | 0.8983 |
| KD student (w=38) FP32 | 60,112 | 236 KB | 248,196 B | 7,996 B | 0.9555 | 0.8761 | 0.9006 |
| **KD student (w=38) INT8** | **60,112** | **89 KB** | **78,279 B** | **11,652 B** | **0.9533** | **0.8736** | **0.8995** |
| Scratch (w=38) FP32 | 60,112 | 236 KB | – | – | 0.9591 | 0.8584 | 0.9152 |

ST Flash / RAM are static figures from ST Edge AI Core `analyze` for the
STM32L4R5ZI (weights + runtime kernel, activations + kernel RAM); "–" marks
variants not run through the ST tool.

**Selected model: the distilled student, INT8.** 1,076 KB → 78 KB of Flash,
F1-B 0.9086 → 0.8995, and 0.8736 at the deployable threshold.

**Two F1 definitions** are reported throughout, because they rank the variants
differently. F1-A takes its threshold from the validation set (normal clips
only), which is what a deployed node can compute. F1-B takes the best threshold
on the test set — an upper bound, not a deployment figure.

## Detection baseline

| | `id_00` | `id_06` |
|---|---|---|
| AUC-ROC | 0.6597 | 0.9457 |
| F1-A (validation P90) | 0.4147 | 0.8416 |
| F1-B (best threshold) | 0.6901 | 0.9086 |
| Naive RMS baseline, AUC | 0.684 | 0.675 |

The fault signature on `id_06` is spectral, and the autoencoder finds what a
signal-energy measure cannot. On `id_00` the anomalies are mostly louder rather
than spectrally different, which is the regime where an RMS threshold already
does the job. Compression was run on `id_06`.

Full tables and the methodology corrections made during the project:
[docs/RESULTS.md](docs/RESULTS.md).

## Repository layout

```
src/
  paths.py                                       project paths (override root with MIMII_ROOT)
  explore_mimii_normal_vs_anomaly.py             first look: waveforms, spectrograms, RMS
  explore_mimii_fixed_ref_and_severity_split.py  mean spectrograms, shared dB reference
  naive_rms_baseline.py                          energy-only baseline
  extract_logmel_features.py                     features + train/val/test split
  train_baseline_autoencoder.py                  FP32 baseline
  evaluate_f1.py                                 F1 under both threshold rules
  plot_f1_vs_threshold.py                        F1 / precision / recall vs threshold
  prune_structured.py                            structured pruning + fine-tuning
  train_student.py                               narrow student, from scratch or by KD
  export_tflite.py / export_pruned_tflite.py     Keras → TFLite
  quantize_int8.py                               post-training INT8 quantization
  compute_f1a.py                                 evaluates every TFLite variant
  plot_compression_tradeoff.py                   F1 vs model size figure
results/   compression results (CSV)
models/    baseline results (JSON), training curves, final .tflite files
figures/   exploration and evaluation figures
stm32/     CubeMX project, main.c, linker script, X-CUBE-AI report
docs/      detailed results
```

## Reproduce

1. Install dependencies (Python 3.11):
   ```bash
   pip install -r requirements.txt
   ```
2. Download the MIMII dataset (fan, 0 dB) from
   [Zenodo](https://zenodo.org/record/3384388) and extract it under `data/`.
   The scripts search for `<machine_id>/normal` and `<machine_id>/abnormal`
   anywhere below `data/`.
3. Run from the repository root:
   ```bash
   python src/extract_logmel_features.py id_06
   python src/train_baseline_autoencoder.py id_06
   python src/evaluate_f1.py id_06
   python src/prune_structured.py id_06 --sparsity 0.5
   python src/train_student.py id_06 --width 38 --mode kd
   python src/export_tflite.py id_06 --model baseline_autoencoder_fp32 kd38
   python src/quantize_int8.py id_06
   python src/compute_f1a.py id_06
   ```

## STM32 deployment

`stm32/` holds only the files written or configured for this project. ST's HAL
drivers, the X-CUBE-AI runtime library and the generated network sources are not
redistributed — open `stm32/STM32.ioc` in STM32CubeMX with the X-CUBE-AI pack
and load a `.tflite` model from `models/id_06/tflite/` to regenerate them. See
[stm32/NOTICE](stm32/NOTICE) for the licensing of the generated files.

## Future work

**On-board energy and latency.** The compression results here are a
pre-deployment sizing study: Flash, RAM and operation counts for the target,
plus detection quality. The measurement chain for the two remaining metrics is
specified and is the next step on the NUCLEO-L4R5ZI-P:

- **Energy per inference (µJ)** — INA219 current sensor on the MCU supply line,
  sampling across a fixed batch of inferences, with the board's IDD jumper used
  to isolate the MCU rail.
- **Latency and CPU cycles** — the Cortex-M4 DWT cycle counter around the
  `ai_run` call, reported over the UART link already configured in
  `stm32/STM32.ioc`.

With those in place the Pareto analysis extends from memory × compute to
energy × memory, which is where the interesting question lies: INT8 trades Flash
for RAM, but whether it also trades energy for RAM depends on how much the
integer kernels save in cycles, and that cannot be settled by static analysis.

**Also open:** a second machine type and the other MIMII SNR levels (−6 dB,
6 dB) to test how far the frontier generalises, and repeated seeds per variant
to put error bars on the detection metrics.

## Data and license

- Code: MIT, see [LICENSE](LICENSE). The STM32CubeMX-generated files under
  `stm32/` are excluded — see [stm32/NOTICE](stm32/NOTICE).
- MIMII dataset: Purohit et al., *MIMII Dataset: Sound Dataset for
  Malfunctioning Industrial Machine Investigation and Inspection*, DCASE 2019
  Workshop. Distributed by Hitachi under CC BY-SA 4.0; not included here.
