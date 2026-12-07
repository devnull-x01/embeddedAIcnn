"""Helpers for generating clean modulation I/Q samples."""

import numpy as np


def generate_bpsk(bits) -> np.ndarray:
    """Convert binary BPSK values into one I/Q sample per symbol."""
    try:
        bits_array = np.asarray(bits, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("bits must contain only binary values (0 or 1)") from error

    if bits_array.ndim != 1:
        raise ValueError("bits must be a one-dimensional sequence")

    if not np.all(np.isin(bits_array, [0.0, 1.0])):
        raise ValueError("bits must contain only binary values (0 or 1)")

    i = 1 - 2 * bits_array
    q = np.zeros_like(i)
    return np.column_stack((i, q))


def _validate_binary_bits(bits) -> np.ndarray:
    """Convert a one-dimensional binary sequence to a float array."""
    try:
        bits_array = np.asarray(bits, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("bits must contain only binary values (0 or 1)") from error

    if bits_array.ndim != 1:
        raise ValueError("bits must be a one-dimensional sequence")

    if not np.all(np.isin(bits_array, [0.0, 1.0])):
        raise ValueError("bits must contain only binary values (0 or 1)")

    return bits_array


def generate_qpsk(bits) -> np.ndarray:
    """Convert pairs of binary values into unit-power QPSK I/Q samples."""
    bits_array = _validate_binary_bits(bits)
    if bits_array.size % 2 != 0:
        raise ValueError("QPSK requires a bit count divisible by 2")

    pairs = bits_array.reshape(-1, 2)
    i = 1 - 2 * pairs[:, 0]
    q = 1 - 2 * pairs[:, 1]
    return np.column_stack((i, q)) / np.sqrt(2)


def generate_16qam(bits) -> np.ndarray:
    """Convert groups of four binary values into 16-QAM I/Q samples."""
    bits_array = _validate_binary_bits(bits)
    if bits_array.size % 4 != 0:
        raise ValueError("16-QAM requires a bit count divisible by 4")

    groups = bits_array.reshape(-1, 4)
    levels = np.array([-3.0, -1.0, 3.0, 1.0])
    i_indices = 2 * groups[:, 0].astype(int) + groups[:, 1].astype(int)
    q_indices = 2 * groups[:, 2].astype(int) + groups[:, 3].astype(int)
    i = levels[i_indices]
    q = levels[q_indices]
    return np.column_stack((i, q)) / np.sqrt(10)


def add_awgn(iq_samples, snr_db, rng: np.random.Generator) -> np.ndarray:
    """Add independent Gaussian noise to an array of I/Q samples."""
    try:
        samples = np.asarray(iq_samples, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("iq_samples must be a finite numeric (N, 2) array") from error

    if samples.ndim != 2 or samples.shape[1] != 2 or samples.shape[0] == 0:
        raise ValueError("iq_samples must be a nonempty array with shape (N, 2)")
    if not np.all(np.isfinite(samples)):
        raise ValueError("iq_samples must contain only finite values")

    try:
        snr_db_value = float(snr_db)
    except (TypeError, ValueError) as error:
        raise ValueError("snr_db must be a finite number") from error
    if not np.isfinite(snr_db_value):
        raise ValueError("snr_db must be a finite number")
    if not isinstance(rng, np.random.Generator):
        raise ValueError("rng must be a NumPy random Generator")

    signal_power = np.mean(samples[:, 0] ** 2 + samples[:, 1] ** 2)
    if signal_power == 0:
        raise ValueError("iq_samples must have nonzero average signal power")

    snr_linear = 10 ** (snr_db_value / 10)
    noise_power = signal_power / snr_linear
    noise_std = np.sqrt(noise_power / 2)
    noise = rng.normal(0, noise_std, size=samples.shape)
    return samples + noise
