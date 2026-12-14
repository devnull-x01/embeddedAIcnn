# Findings

Source run: `results/run_20261214T095022.376859Z`. Predictions were regenerated from the saved checkpoints and the configured deterministic split (3,150 test samples). They were checked against saved test accuracy values before writing this file.

## Accuracy and uncertainty

Accuracy intervals are 95% Wilson score intervals. Difference intervals are 95% paired bootstrap intervals for accuracy difference versus the 128-sample model, stratified by SNR, using 20,000 resamples. Differences are percentage points. Comparisons are exploratory and are not adjusted for multiple comparisons.

| Strategy | Scope | Accuracy | 95% accuracy CI | Difference vs 128 (pp) | 95% paired CI (pp) | Interpretation |
| --- | --- | --- | --- | --- | --- | --- |
| 16 | Overall | 64.44% | [62.76%, 66.10%] | -11.52 | [-13.52, -9.56] | CI excludes 0; exploratory |
| 16 | -10 dB | 36.67% | [32.34%, 41.21%] | -9.11 | [-15.33, -2.67] | CI excludes 0; exploratory |
| 16 | -5 dB | 42.22% | [37.74%, 46.83%] | -14.67 | [-21.11, -8.22] | CI excludes 0; exploratory |
| 16 | 0 dB | 58.22% | [53.61%, 62.69%] | -10.67 | [-16.89, -4.44] | CI excludes 0; exploratory |
| 16 | 5 dB | 70.89% | [66.53%, 74.90%] | -4.89 | [-10.45, +0.67] | Too small/unresolved |
| 16 | 10 dB | 80.89% | [77.00%, 84.25%] | -10.89 | [-14.89, -6.89] | CI excludes 0; exploratory |
| 16 | 15 dB | 80.22% | [76.29%, 83.64%] | -16.22 | [-19.78, -12.67] | CI excludes 0; exploratory |
| 16 | 20 dB | 82.00% | [78.18%, 85.27%] | -14.22 | [-17.78, -10.67] | CI excludes 0; exploratory |
| 32 | Overall | 67.40% | [65.74%, 69.01%] | -8.57 | [-10.44, -6.67] | CI excludes 0; exploratory |
| 32 | -10 dB | 38.00% | [33.63%, 42.57%] | -7.78 | [-13.78, -1.78] | CI excludes 0; exploratory |
| 32 | -5 dB | 49.56% | [44.96%, 54.16%] | -7.33 | [-13.56, -1.11] | CI excludes 0; exploratory |
| 32 | 0 dB | 64.67% | [60.14%, 68.94%] | -4.22 | [-9.78, +1.33] | Too small/unresolved |
| 32 | 5 dB | 70.67% | [66.30%, 74.68%] | -5.11 | [-10.44, +0.22] | Too small/unresolved |
| 32 | 10 dB | 83.11% | [79.37%, 86.29%] | -8.67 | [-12.67, -4.89] | CI excludes 0; exploratory |
| 32 | 15 dB | 82.22% | [78.42%, 85.48%] | -14.22 | [-17.56, -10.89] | CI excludes 0; exploratory |
| 32 | 20 dB | 83.56% | [79.85%, 86.69%] | -12.67 | [-16.00, -9.56] | CI excludes 0; exploratory |
| 64 | Overall | 71.11% | [69.50%, 72.67%] | -4.86 | [-6.44, -3.27] | CI excludes 0; exploratory |
| 64 | -10 dB | 42.22% | [37.74%, 46.83%] | -3.56 | [-8.44, +1.56] | Too small/unresolved |
| 64 | -5 dB | 52.44% | [47.83%, 57.02%] | -4.44 | [-9.78, +0.89] | Too small/unresolved |
| 64 | 0 dB | 69.56% | [65.15%, 73.63%] | +0.67 | [-3.78, +5.11] | Too small/unresolved |
| 64 | 5 dB | 76.00% | [71.84%, 79.72%] | +0.22 | [-4.00, +4.44] | Too small/unresolved |
| 64 | 10 dB | 84.44% | [80.81%, 87.50%] | -7.33 | [-10.89, -3.78] | CI excludes 0; exploratory |
| 64 | 15 dB | 86.89% | [83.46%, 89.70%] | -9.56 | [-12.44, -6.89] | CI excludes 0; exploratory |
| 64 | 20 dB | 86.22% | [82.73%, 89.10%] | -10.00 | [-13.11, -7.11] | CI excludes 0; exploratory |
| 128 | Overall | 75.97% | [74.45%, 77.43%] | N/A | N/A | Baseline |
| 128 | -10 dB | 45.78% | [41.23%, 50.40%] | N/A | N/A | Baseline |
| 128 | -5 dB | 56.89% | [52.27%, 61.39%] | N/A | N/A | Baseline |
| 128 | 0 dB | 68.89% | [64.47%, 72.99%] | N/A | N/A | Baseline |
| 128 | 5 dB | 75.78% | [71.61%, 79.51%] | N/A | N/A | Baseline |
| 128 | 10 dB | 91.78% | [88.87%, 93.98%] | N/A | N/A | Baseline |
| 128 | 15 dB | 96.44% | [94.30%, 97.80%] | N/A | N/A | Baseline |
| 128 | 20 dB | 96.22% | [94.03%, 97.63%] | N/A | N/A | Baseline |
| adaptive | Overall | 75.05% | [73.51%, 76.53%] | -0.92 | [-1.56, -0.29] | CI excludes 0; exploratory |
| adaptive | -10 dB | 45.11% | [40.57%, 49.73%] | -0.67 | [-2.00, +0.67] | Too small/unresolved |
| adaptive | -5 dB | 57.78% | [53.17%, 62.26%] | +0.89 | [+0.00, +2.00] | Too small/unresolved |
| adaptive | 0 dB | 69.11% | [64.70%, 73.20%] | +0.22 | [-1.56, +2.00] | Too small/unresolved |
| adaptive | 5 dB | 76.00% | [71.84%, 79.72%] | +0.22 | [-2.22, +2.67] | Too small/unresolved |
| adaptive | 10 dB | 91.33% | [88.37%, 93.60%] | -0.44 | [-2.00, +1.11] | Too small/unresolved |
| adaptive | 15 dB | 92.44% | [89.63%, 94.54%] | -4.00 | [-6.00, -2.22] | CI excludes 0; exploratory |
| adaptive | 20 dB | 93.56% | [90.90%, 95.48%] | -2.67 | [-4.22, -1.33] | CI excludes 0; exploratory |

Rows labeled **Too small/unresolved** have paired intervals including zero, so the observed difference does not support a directional claim at this precision; this is not evidence that the models are equivalent. Rows labeled **CI excludes 0; exploratory** are unadjusted and should not be treated as confirmatory given the many comparisons.

Observed differences too small/unresolved by the paired interval criterion: 16 at 5.0 dB, 32 at 0.0 dB, 32 at 5.0 dB, 64 at -10.0 dB, 64 at -5.0 dB, 64 at 0.0 dB, 64 at 5.0 dB, adaptive at -10.0 dB, adaptive at -5.0 dB, adaptive at 0.0 dB, adaptive at 5.0 dB, adaptive at 10.0 dB

## Misclassifications by strategy and SNR

Each entry lists every nonzero off-diagonal true->predicted class count and its percentage of that true class at the stated SNR. Row support is 150 per class and SNR in this run.

| Strategy | SNR | Confused classes (count; row %) |
| --- | --- | --- |
| 16 | -10 dB | BPSK->QPSK: 27 (18.0%); BPSK->16-QAM: 60 (40.0%); QPSK->BPSK: 51 (34.0%); QPSK->16-QAM: 77 (51.3%); 16-QAM->BPSK: 43 (28.7%); 16-QAM->QPSK: 27 (18.0%) |
| 16 | -5 dB | BPSK->QPSK: 71 (47.3%); BPSK->16-QAM: 11 (7.3%); QPSK->BPSK: 25 (16.7%); QPSK->16-QAM: 43 (28.7%); 16-QAM->BPSK: 36 (24.0%); 16-QAM->QPSK: 74 (49.3%) |
| 16 | 0 dB | BPSK->QPSK: 16 (10.7%); BPSK->16-QAM: 16 (10.7%); QPSK->BPSK: 4 (2.7%); QPSK->16-QAM: 57 (38.0%); 16-QAM->BPSK: 13 (8.7%); 16-QAM->QPSK: 82 (54.7%) |
| 16 | 5 dB | BPSK->QPSK: 1 (0.7%); BPSK->16-QAM: 2 (1.3%); QPSK->16-QAM: 42 (28.0%); 16-QAM->BPSK: 2 (1.3%); 16-QAM->QPSK: 84 (56.0%) |
| 16 | 10 dB | QPSK->16-QAM: 17 (11.3%); 16-QAM->QPSK: 69 (46.0%) |
| 16 | 15 dB | QPSK->16-QAM: 1 (0.7%); 16-QAM->QPSK: 88 (58.7%) |
| 16 | 20 dB | 16-QAM->QPSK: 81 (54.0%) |
| 32 | -10 dB | BPSK->QPSK: 64 (42.7%); BPSK->16-QAM: 19 (12.7%); QPSK->BPSK: 48 (32.0%); QPSK->16-QAM: 39 (26.0%); 16-QAM->BPSK: 40 (26.7%); 16-QAM->QPSK: 69 (46.0%) |
| 32 | -5 dB | BPSK->QPSK: 48 (32.0%); BPSK->16-QAM: 10 (6.7%); QPSK->BPSK: 24 (16.0%); QPSK->16-QAM: 39 (26.0%); 16-QAM->BPSK: 16 (10.7%); 16-QAM->QPSK: 90 (60.0%) |
| 32 | 0 dB | BPSK->QPSK: 1 (0.7%); BPSK->16-QAM: 18 (12.0%); QPSK->BPSK: 5 (3.3%); QPSK->16-QAM: 58 (38.7%); 16-QAM->BPSK: 7 (4.7%); 16-QAM->QPSK: 70 (46.7%) |
| 32 | 5 dB | QPSK->16-QAM: 53 (35.3%); 16-QAM->QPSK: 79 (52.7%) |
| 32 | 10 dB | QPSK->16-QAM: 7 (4.7%); 16-QAM->QPSK: 69 (46.0%) |
| 32 | 15 dB | QPSK->16-QAM: 1 (0.7%); 16-QAM->QPSK: 79 (52.7%) |
| 32 | 20 dB | 16-QAM->QPSK: 74 (49.3%) |
| 64 | -10 dB | BPSK->QPSK: 49 (32.7%); BPSK->16-QAM: 23 (15.3%); QPSK->BPSK: 39 (26.0%); QPSK->16-QAM: 30 (20.0%); 16-QAM->BPSK: 38 (25.3%); 16-QAM->QPSK: 81 (54.0%) |
| 64 | -5 dB | BPSK->QPSK: 19 (12.7%); BPSK->16-QAM: 31 (20.7%); QPSK->BPSK: 15 (10.0%); QPSK->16-QAM: 66 (44.0%); 16-QAM->BPSK: 8 (5.3%); 16-QAM->QPSK: 75 (50.0%) |
| 64 | 0 dB | BPSK->16-QAM: 4 (2.7%); QPSK->BPSK: 1 (0.7%); QPSK->16-QAM: 77 (51.3%); 16-QAM->QPSK: 55 (36.7%) |
| 64 | 5 dB | QPSK->16-QAM: 59 (39.3%); 16-QAM->QPSK: 49 (32.7%) |
| 64 | 10 dB | QPSK->16-QAM: 17 (11.3%); 16-QAM->QPSK: 53 (35.3%) |
| 64 | 15 dB | 16-QAM->QPSK: 59 (39.3%) |
| 64 | 20 dB | 16-QAM->QPSK: 62 (41.3%) |
| 128 | -10 dB | BPSK->QPSK: 24 (16.0%); BPSK->16-QAM: 43 (28.7%); QPSK->BPSK: 29 (19.3%); QPSK->16-QAM: 59 (39.3%); 16-QAM->BPSK: 32 (21.3%); 16-QAM->QPSK: 57 (38.0%) |
| 128 | -5 dB | BPSK->QPSK: 1 (0.7%); BPSK->16-QAM: 32 (21.3%); QPSK->BPSK: 3 (2.0%); QPSK->16-QAM: 127 (84.7%); 16-QAM->BPSK: 3 (2.0%); 16-QAM->QPSK: 28 (18.7%) |
| 128 | 0 dB | QPSK->16-QAM: 130 (86.7%); 16-QAM->QPSK: 10 (6.7%) |
| 128 | 5 dB | QPSK->16-QAM: 106 (70.7%); 16-QAM->QPSK: 3 (2.0%) |
| 128 | 10 dB | QPSK->16-QAM: 23 (15.3%); 16-QAM->QPSK: 14 (9.3%) |
| 128 | 15 dB | 16-QAM->QPSK: 16 (10.7%) |
| 128 | 20 dB | 16-QAM->QPSK: 17 (11.3%) |
| adaptive | -10 dB | BPSK->QPSK: 23 (15.3%); BPSK->16-QAM: 42 (28.0%); QPSK->BPSK: 38 (25.3%); QPSK->16-QAM: 53 (35.3%); 16-QAM->BPSK: 36 (24.0%); 16-QAM->QPSK: 55 (36.7%) |
| adaptive | -5 dB | BPSK->QPSK: 1 (0.7%); BPSK->16-QAM: 27 (18.0%); QPSK->BPSK: 9 (6.0%); QPSK->16-QAM: 121 (80.7%); 16-QAM->BPSK: 4 (2.7%); 16-QAM->QPSK: 28 (18.7%) |
| adaptive | 0 dB | BPSK->16-QAM: 1 (0.7%); QPSK->BPSK: 5 (3.3%); QPSK->16-QAM: 117 (78.0%); 16-QAM->BPSK: 2 (1.3%); 16-QAM->QPSK: 14 (9.3%) |
| adaptive | 5 dB | QPSK->16-QAM: 90 (60.0%); 16-QAM->QPSK: 18 (12.0%) |
| adaptive | 10 dB | QPSK->16-QAM: 17 (11.3%); 16-QAM->QPSK: 22 (14.7%) |
| adaptive | 15 dB | 16-QAM->QPSK: 34 (22.7%) |
| adaptive | 20 dB | 16-QAM->QPSK: 29 (19.3%) |

## Provenance and scope

Checkpoint selection and the adaptive confidence threshold were validation-only. The test set is used here solely for final accuracy, confusion, compute/fallback reporting, and uncertainty estimates. The generated comparisons do not change the saved models or threshold.

Sources: `../evaluate.py`, `../adaptive.py`, `../dataset.py`, `../model.py`, `../results/run_20261214T095022.376859Z/evaluation/test_metrics.json`, and the four saved checkpoints in the timestamped run.
