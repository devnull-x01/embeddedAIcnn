# Results tables

Source run: `results/run_20261214T095022.376859Z`.
Test set: 3,150 samples. Accuracy and differences are from the held-out test set; differences are percentage points (pp) against the 128-sample model.

## Accuracy by SNR and difference from 128 samples

| Strategy | Scope | Accuracy | Difference (pp) | Fallback rate |
| --- | --- | --- | --- | --- |
| 16 | Overall | 64.44% | -11.52 | N/A |
| 16 | -10 dB | 36.67% | -9.11 | N/A |
| 16 | -5 dB | 42.22% | -14.67 | N/A |
| 16 | 0 dB | 58.22% | -10.67 | N/A |
| 16 | 5 dB | 70.89% | -4.89 | N/A |
| 16 | 10 dB | 80.89% | -10.89 | N/A |
| 16 | 15 dB | 80.22% | -16.22 | N/A |
| 16 | 20 dB | 82.00% | -14.22 | N/A |
| 32 | Overall | 67.40% | -8.57 | N/A |
| 32 | -10 dB | 38.00% | -7.78 | N/A |
| 32 | -5 dB | 49.56% | -7.33 | N/A |
| 32 | 0 dB | 64.67% | -4.22 | N/A |
| 32 | 5 dB | 70.67% | -5.11 | N/A |
| 32 | 10 dB | 83.11% | -8.67 | N/A |
| 32 | 15 dB | 82.22% | -14.22 | N/A |
| 32 | 20 dB | 83.56% | -12.67 | N/A |
| 64 | Overall | 71.11% | -4.86 | N/A |
| 64 | -10 dB | 42.22% | -3.56 | N/A |
| 64 | -5 dB | 52.44% | -4.44 | N/A |
| 64 | 0 dB | 69.56% | +0.67 | N/A |
| 64 | 5 dB | 76.00% | +0.22 | N/A |
| 64 | 10 dB | 84.44% | -7.33 | N/A |
| 64 | 15 dB | 86.89% | -9.56 | N/A |
| 64 | 20 dB | 86.22% | -10.00 | N/A |
| 128 | Overall | 75.97% | +0.00 | N/A |
| 128 | -10 dB | 45.78% | +0.00 | N/A |
| 128 | -5 dB | 56.89% | +0.00 | N/A |
| 128 | 0 dB | 68.89% | +0.00 | N/A |
| 128 | 5 dB | 75.78% | +0.00 | N/A |
| 128 | 10 dB | 91.78% | +0.00 | N/A |
| 128 | 15 dB | 96.44% | +0.00 | N/A |
| 128 | 20 dB | 96.22% | +0.00 | N/A |
| adaptive | Overall | 75.05% | -0.92 | 53.65% |
| adaptive | -10 dB | 45.11% | -0.67 | 89.56% |
| adaptive | -5 dB | 57.78% | +0.89 | 83.78% |
| adaptive | 0 dB | 69.11% | +0.22 | 61.33% |
| adaptive | 5 dB | 76.00% | +0.22 | 46.22% |
| adaptive | 10 dB | 91.33% | -0.44 | 42.89% |
| adaptive | 15 dB | 92.44% | -4.00 | 28.44% |
| adaptive | 20 dB | 93.56% | -2.67 | 23.33% |

## Per-class precision, recall, and F1

| Strategy | Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- | --- |
| 16 | BPSK | 82.94% | 80.57% | 81.74% | 1050 |
| 16 | QPSK | 54.18% | 69.81% | 61.01% | 1050 |
| 16 | 16-QAM | 58.04% | 42.95% | 49.37% | 1050 |
| 32 | BPSK | 86.41% | 84.76% | 85.58% | 1050 |
| 32 | QPSK | 54.69% | 73.90% | 62.86% | 1050 |
| 32 | 16-QAM | 65.19% | 43.52% | 52.20% | 1050 |
| 64 | BPSK | 90.15% | 88.00% | 89.06% | 1050 |
| 64 | QPSK | 59.78% | 71.05% | 64.93% | 1050 |
| 64 | 16-QAM | 64.99% | 54.29% | 59.16% | 1050 |
| 128 | BPSK | 93.41% | 90.48% | 91.92% | 1050 |
| 128 | QPSK | 77.12% | 54.57% | 63.92% | 1050 |
| 128 | 16-QAM | 62.59% | 82.86% | 71.31% | 1050 |
| adaptive | BPSK | 91.05% | 91.05% | 91.05% | 1050 |
| adaptive | QPSK | 72.82% | 57.14% | 64.03% | 1050 |
| adaptive | 16-QAM | 63.32% | 76.95% | 69.48% | 1050 |

## Parameters and compute

| Strategy | Parameters | MACs / inference | Average MACs | Test fallback rate |
| --- | --- | --- | --- | --- |
| 16 | 1,843 | 27,232 | 27,232.00 | N/A |
| 32 | 1,843 | 54,368 | 54,368.00 | N/A |
| 64 | 1,843 | 108,640 | 108,640.00 | N/A |
| 128 | 1,843 | 217,184 | 217,184.00 | N/A |
| adaptive | 3,686 | N/A | 170,888.94 | 53.65% |

MAC counts cover convolutional and linear multiply-accumulates from `adaptive.py`; adaptive average MACs are short-model MACs plus the observed test fallback rate times 128-sample model MACs. Fallback rate is reported, not used to select the threshold.

Source files: `../results/run_20261214T095022.376859Z/evaluation/metrics.csv`, `../results/run_20261214T095022.376859Z/evaluation/per_class_metrics.csv`, `../results/run_20261214T095022.376859Z/evaluation/complexity.csv`, and `../results/run_20261214T095022.376859Z/evaluation/test_metrics.json`.
