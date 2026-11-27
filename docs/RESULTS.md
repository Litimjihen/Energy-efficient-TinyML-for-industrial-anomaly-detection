# Results and methodology notes

Dataset: MIMII, fan, 0 dB SNR, microphone channel 0. All numbers below are
software results (Python / TFLite interpreter) or static memory figures from
ST Edge AI Core.

## 1. Fixed experimental setup

| Parameter | Value |
|---|---|
| Machine IDs | `id_00` (hard case), `id_06` (favourable case) |
| n_fft / hop_length | 1024 / 512 |
| n_mels | 128 |
| Stacked frames | 5 → 640-dim input vector |
| Vectors per clip | 309 (10 s clips) |
| Normalization | mean / std of the training set only |
| Test split | balanced (n_test_normal = n_test_abnormal) |
| Seed | 42 |

Five unreadable `.wav` files (zeroed header) in `fan/id_06` are filtered out
before the split.

## 2. Baseline architecture

Symmetric dense autoencoder: `640 → [128×4] → 8 → [128×4] → 640`,
BatchNorm + ReLU after each Dense layer, linear output, MSE loss, Adam 1e-3,
early stopping (patience 10). **269,992 FP32 parameters.**

Architecture selection on `id_00`:

| Config | Params | AUC-ROC | Selected |
|---|---|---|---|
| n_mels=64, bottleneck=8 | 187,752 | 0.6273 | no |
| **n_mels=128, bottleneck=8** | **269,992** | **0.6597** | **yes** |
| n_mels=128, bottleneck=16 | 272,080 | 0.6407 | no |

A second run of the selected config gave 0.6549 (training variance).

## 3. Baseline results on both machines

| | `id_00` (hard) | `id_06` (favourable) |
|---|---|---|
| Clips (normal / abnormal) | 1011 / 407 | ~1013 / 358 |
| **AUC-ROC** | **0.6597** | **0.9457** |
| **F1-A** (val percentile 90) | **0.4147** | **0.8416** |
| F1-A (percentile 95) | 0.3437 | 0.7388 |
| F1-A (percentile 99) | 0.1057 | 0.2579 |
| F1-B (best threshold on test) | 0.6901 | 0.9086 |
| Trivial classifier F1 (balanced set) | 0.667 | 0.667 |
| **Gain over trivial (F1-B − 0.667)** | **+0.023** | **+0.242** |
| Hitachi official baseline (AUC) | 0.634 | 0.982 |

- **F1-A**: threshold set on the validation set only (normal data), aggregated
  per clip. Realistic deployment figure.
- **F1-B**: best threshold found on the test set. Upper bound, not a
  deployment figure.
- The 90th percentile is chosen on a cost argument (a false alarm costs an
  inspection, a missed fault costs unplanned downtime), not by looking at
  test F1.

**Naive RMS baseline** (score = clip energy): AUC 0.684 on `id_00`, 0.675 on
`id_06`. On `id_00` the anomalies are mostly louder, which is the regime an RMS
threshold already handles; on `id_06` the fault signature is spectral and
invisible to an energy measure, and the autoencoder reaches 0.946 against the
baseline's 0.675.

## 4. Compression constraint

A compressed variant is accepted if **F1-B ≥ 0.95 × F1-B(baseline of the same
machine)**, i.e. at most a 5 % relative loss. For `id_06`: F1-B ≥ 0.8632.

## 5. Post-training INT8 quantization (`id_06`)

Memory figures from ST Edge AI Core `analyze` (model + runtime only, target
STM32L4R5ZI, Cortex-M4F):

| Variant | Flash | RAM | AUC | F1-B | Storage ratio | Constraint |
|---|---|---|---|---|---|---|
| FP32 | 1,076,204 B | 8,356 B | 0.9457 | 0.9086 | 1.00× | reference |
| INT8 (full-integer I/O) | 291,007 B | 11,920 B | 0.9439 | 0.9082 | 3.70× | pass |

**RAM goes up under INT8 quantization** (activations 3,072 B → 7,424 B):
integer inference accumulates in int32 before requantizing to int8, and those
intermediates need their own buffers. Storage shrinks, working memory grows.

The float-I/O INT8 variant gives the same accuracy but is rejected by
ST Edge AI Core (hybrid float/INT8 graph), so full-integer I/O is the only
deployable INT8 option.

The quantization noise hypothesis (noise on both terms of the reconstruction
error should amplify the error) was tested and **not confirmed**:
−0.0018 AUC, −0.0004 F1-B.

## 6. All compression variants (`id_06`)

All variants evaluated with the same code path (`python src/compute_f1a.py id_06`,
TFLite interpreter). Raw data: [`results/compression_id06.csv`](../results/compression_id06.csv).

| Variant | Params | TFLite size | ST Flash | ST RAM | AUC | F1-A | F1-B |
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

ST Flash / RAM come from ST Edge AI Core `analyze` (weights + runtime kernel,
activations + kernel RAM); "–" means the variant was not run through the ST tool.

![Compression trade-off](../figures/id_06/compression_tradeoff.png)

**Reading**

- **Selected model: KD student, INT8.** Flash 1,076 KB → 78 KB (**13.7×**),
  F1-B 0.9086 → 0.8995 (−1.0 %, well within the −5 % constraint), F1-A at
  the deployable threshold 0.874.
- **Every variant passes the constraint**, and the 50 % pruned model is
  slightly *better* than the baseline: the baseline is over-parameterized for
  this machine.
- **Distillation does not beat training the same small network from scratch**
  (F1-B 0.9006 vs 0.9152, AUC 0.9555 vs 0.9591). Pruning to 70 %, KD and
  training from scratch all end up with the same 640→38×4→8→38×4→640
  architecture and comparable scores. These are single runs (seed 42), so
  differences of ~0.01 F1 are within training variance.
- **RAM grows under INT8** for every model measured (see §5).

## 7. Methodology corrections

Issues found during the project and how they were fixed:

| Issue | Fix | Impact |
|---|---|---|
| `power_to_db(ref=np.max)` normalizes each clip by its own maximum | Shared global dB reference (exploration figures) | Cross-clip comparisons become valid |
| Alphabetical sampling (`sorted()[:N]`) | Seeded random sampling (`rng.choice`) | Low-RMS anomaly subgroup recovered (n=188 vs 0); the naive RMS AUC of 1.0 was an artefact |
| Harmonic bands at ~512 Hz read as a fault signature | Checked on the mean of 300 clips | Present in normal clips too; interpretation dropped |
| Hard-coded file counts | Split by proportions | Actual counts used (1011 normal / 407 abnormal on `id_00`) |
| Different colour scales between subplots | Shared `vmin` / `vmax` | Honest visual comparison |
| **Threshold A computed on per-vector errors, applied to per-clip scores** | **Aggregate per clip before taking the percentile** | **F1-A on `id_06`: 0.6206 → 0.8416** (a mean of 309 vectors has much lower variance) |
| "Plateau width" metric on F1 vs threshold | Replaced by gain over the trivial classifier | The old metric counted the region where the model does nothing (F1 = 0.667) as a plateau |
| Pareto constraint as an absolute constant (0.655, from `id_00`) | Relative rule per machine | On `id_06` the constant would have allowed a 28 % drop labelled "−5 %" |

## 8. Scope of the reported numbers

- Memory figures are static analysis from ST Edge AI Core for the STM32L4R5ZI;
  detection metrics come from the TFLite interpreter.
- Energy per inference and on-silicon latency are not measured here. The
  measurement chain (INA219 on the supply line, DWT cycle counter) is
  specified and is the next step; see Future work in the README.
- Compression was run on `id_06`, at 0 dB SNR, one seed per variant.
- F1-A is the deployable figure (threshold from validation, normal clips only);
  F1-B uses the best threshold on the test set and is an upper bound.
