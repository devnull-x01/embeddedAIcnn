"""Reproducible noisy modulation windows for classifier experiments."""

import numpy as np

from signals import add_awgn, generate_16qam, generate_bpsk, generate_qpsk


MODULATION_LABELS = {"BPSK": 0, "QPSK": 1, "16-QAM": 2}
SNR_VALUES = (-10, -5, 0, 5, 10, 15, 20)
WINDOW_LENGTHS = (16, 32, 64, 128)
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


def _shuffle_split(x, y, snr, realization_id, rng):
    """Shuffle aligned full windows and expose their exact prefixes."""
    permutation = rng.permutation(len(y))
    x = x[permutation]
    y = y[permutation]
    snr = snr[permutation]
    realization_id = realization_id[permutation]
    split = {"X": x, "y": y, "snr_db": snr, "realization_id": realization_id}
    for length in WINDOW_LENGTHS:
        split[f"X_{length}"] = x[:, :length, :]
    split["X_short"] = split["X_32"]
    return split


def build_dataset(
    seed: int = 2026,
    windows_per_pair: int = 1000,
    snr_values=SNR_VALUES,
    window_length: int = 128,
):
    """Build reproducible split-isolated prefixes of shared 128-sample signals."""
    if not isinstance(windows_per_pair, (int, np.integer)) or windows_per_pair < 7:
        raise ValueError("windows_per_pair must be an integer of at least 7")
    if not isinstance(window_length, (int, np.integer)) or window_length != 128:
        raise ValueError("window_length must be 128 to create shared prefixes")
    snr_values = tuple(snr_values)
    if not snr_values:
        raise ValueError("snr_values must contain at least one SNR")
    split_sizes = _split_count(windows_per_pair)
    rng = np.random.default_rng(seed)
    split_windows = {"train": [], "validation": [], "test": []}
    split_labels = {"train": [], "validation": [], "test": []}
    split_snrs = {"train": [], "validation": [], "test": []}
    split_ids = {"train": [], "validation": [], "test": []}

    for modulation, label in MODULATION_LABELS.items():
        for snr_db in snr_values:
            assignment = rng.permutation(windows_per_pair)
            train_end = split_sizes[0]
            validation_end = train_end + split_sizes[1]
            split_for_index = np.full(windows_per_pair, "test", dtype=object)
            split_for_index[assignment[:train_end]] = "train"
            split_for_index[assignment[train_end:validation_end]] = "validation"
            for index in range(windows_per_pair):
                split_name = split_for_index[index]
                window = generate_window(modulation, snr_db, 128, rng)
                split_windows[split_name].append(window)
                split_labels[split_name].append(label)
                split_snrs[split_name].append(snr_db)
                split_ids[split_name].append(f"{label}:{snr_db:g}:{index}")

    return {
        split_name: _shuffle_split(
            np.stack(split_windows[split_name]),
            np.asarray(split_labels[split_name], dtype=int),
            np.asarray(split_snrs[split_name], dtype=float),
            np.asarray(split_ids[split_name]),
            rng,
        )
        for split_name in ("train", "validation", "test")
    }
