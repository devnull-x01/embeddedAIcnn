# Run facts

Timestamped run: `run_20261214T095022.376859Z`.
Run commit: `2566dc6497a2e5761d78ce2354891b2e48e285df`.

## Data generation

- Input: raw I/Q samples; each generated realization has 128 samples and is used to form exact prefixes of lengths 16, 32, 64, 128.
- Modulations/classes: BPSK, QPSK, 16-QAM.
- Constellations: BPSK maps bit 0/1 to I=+1/-1 and Q=0; QPSK maps bit pairs to I/Q signs at 1/sqrt(2); 16-QAM uses levels [-3, -1, 3, 1]/sqrt(10) for each axis in the implementation's bit order.
- Samples per class/SNR pair: 1,000.
- SNR grid (dB): -10, -5, 0, 5, 10, 15, 20.
- Noise: AWGN, generated per realization using measured mean I/Q signal power and the requested SNR; independent Gaussian noise is added to I and Q with standard deviation sqrt(noise_power / 2).
- Splitting is performed on full 128-sample realizations before prefix creation; realization identifiers do not cross splits.
- Per class/SNR pair split: 700 train, 150 validation, 150 test.
- Total split sizes: 14,700 train, 3,150 validation, 3,150 test; saved test metrics report 3,150 test samples.
- Seed: 2026 (NumPy `default_rng` data generation and PyTorch training).

## Model and training

- Architecture: Conv1d(2->16, kernel=5, padding=2), Conv1d(16->32, kernel=3, padding=1), Linear(32->3); ReLU after each convolution, temporal mean pooling, then the classifier.
- Fixed input lengths: 16, 32, 64, 128; parameters per fixed model: 1,843.
- Optimizer: Adam; loss: CrossEntropyLoss; learning rate: 0.001; batch size: 64; epochs: 10.
- Best checkpoint is selected by validation accuracy.

## Adaptive rule and compute

- Run rule: always infer with the 32-sample model; if maximum softmax confidence is below the selected threshold, use the 128-sample model.
- Threshold: 0.547175228596; selected using validation only, with the lowest-MAC operating point within 1 percentage point of the always-128 validation accuracy.
- Selected validation accuracy: 75.14%; always-128 validation accuracy: 76.13%.
- Test fallback rate: 53.65%; this is descriptive and was not used to select the threshold.
- MAC counts include convolutional and linear multiply-accumulates; activation, pooling, softmax, and memory-transfer operations are not counted. Adaptive test average MACs are computed from the observed test fallback rate.

## Software and hardware

| Component | Version / value |
| --- | --- |
| python | 3.14.2 |
| numpy | 2.5.5 |
| torch | 2.15.0+cu132 |
| matplotlib | 3.11.2 |
| pytest (handoff verification) | 9.2.0; not captured in run |

- Configured run device: cpu. Exact CPU model, host hardware, and operating system: **UNKNOWN** (not captured in the run manifest).
- pytest version is shown for handoff verification only; it was not captured as part of the timestamped run.

## Sources

- Run configuration and saved seed: `../results/run_20261214T095022.376859Z/config.json`, `../results/run_20261214T095022.376859Z/run_manifest.json`
- Modulation labels, SNR grid, split and shared prefixes: `../dataset.py`
- Constellation mappings and AWGN generation: `../signals.py`, `../dataset.py`
- Architecture: `../model.py`
- Training procedure and checkpoint selection: `../train.py`
- Adaptive rule and MAC estimator: `../adaptive.py`, `../evaluate.py`
- Validation threshold selection and test evaluation: `../evaluate.py`, `../results/run_20261214T095022.376859Z/evaluation/adaptive_validation.json`, `../results/run_20261214T095022.376859Z/evaluation/test_metrics.json`
- Saved evaluation artifact values: `../results/run_20261214T095022.376859Z/evaluation/*.csv` and `../results/run_20261214T095022.376859Z/evaluation/test_metrics.json`
