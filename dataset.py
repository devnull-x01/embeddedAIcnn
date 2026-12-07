"""Reproducible noisy modulation windows for classifier experiments."""

import numpy as np

from signals import add_awgn, generate_16qam, generate_bpsk, generate_qpsk


MODULATION_LABELS = {"BPSK": 0, "QPSK": 1, "16-QAM": 2}
SNR_VALUES = (-10, -5, 0, 5, 10, 15, 20)
SHORT_WINDOW_LENGTH = 32


def generate_window(
    modulation: str,
    snr_db: float,
    window_length: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate one noisy I/Q window for a modulation and SNR."""
    if modulation not in MODULATION_LABELS:
        raise ValueError(f"unsupported modulation: {modulation!r}")
    if not isinstance(window_length, (int, np.integer)) or window_length <= 0:
        raise ValueError("window_length must be a positive integer")
    if not isinstance(rng, np.random.Generator):
        raise ValueError("rng must be a NumPy random Generator")

    bits_per_symbol = {"BPSK": 1, "QPSK": 2, "16-QAM": 4}[modulation]
    bit_count = window_length * bits_per_symbol
    bits = rng.integers(0, 2, size=bit_count)

    if modulation == "BPSK":
        clean = generate_bpsk(bits)
    elif modulation == "QPSK":
        clean = generate_qpsk(bits)
    else:
        clean = generate_16qam(bits)

    return add_awgn(clean, snr_db, rng)


def _split_count(window_count: int) -> tuple[int, int, int]:
    """Return a 70/15/15 split, assigning remainders deterministically."""
    train_count = int(window_count * 0.70)
    validation_count = int(window_count * 0.15)
    test_count = window_count - train_count - validation_count
    return train_count, validation_count, test_count


def _make_split(windows, labels, snrs, rng):
    """Stack and shuffle aligned split arrays."""
    x = np.stack(windows)
    y = np.asarray(labels, dtype=int)
    snr = np.asarray(snrs, dtype=float)
    permutation = rng.permutation(len(y))
    x = x[permutation]
    y = y[permutation]
    snr = snr[permutation]
    return {
        "X": x,
        "X_short": x[:, :SHORT_WINDOW_LENGTH, :],
        "y": y,
        "snr_db": snr,
    }


def build_dataset(
    seed: int = 2026,
    windows_per_pair: int = 1000,
    snr_values=SNR_VALUES,
    window_length: int = 128,
):
    """Build reproducible train, validation, and test datasets."""
    if not isinstance(windows_per_pair, (int, np.integer)) or windows_per_pair <= 0:
        raise ValueError("windows_per_pair must be a positive integer")
    if not isinstance(window_length, (int, np.integer)):
        raise ValueError("window_length must be a positive integer")
    if window_length < SHORT_WINDOW_LENGTH:
        raise ValueError("window_length must be at least 32")

    split_sizes = _split_count(windows_per_pair)
    rng = np.random.default_rng(seed)
    split_windows = {"train": [], "validation": [], "test": []}
    split_labels = {"train": [], "validation": [], "test": []}
    split_snrs = {"train": [], "validation": [], "test": []}

    for modulation, label in MODULATION_LABELS.items():
        for snr_db in snr_values:
            for split_name, split_size in zip(
                ("train", "validation", "test"), split_sizes
            ):
                for _ in range(split_size):
                    window = generate_window(modulation, snr_db, window_length, rng)
                    split_windows[split_name].append(window)
                    split_labels[split_name].append(label)
                    split_snrs[split_name].append(snr_db)

    return {
        split_name: _make_split(
            split_windows[split_name],
            split_labels[split_name],
            split_snrs[split_name],
            rng,
        )
        for split_name in ("train", "validation", "test")
    }
