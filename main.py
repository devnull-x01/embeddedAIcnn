"""Entry point for the embedded AI term project."""

import numpy as np

from signals import add_awgn, generate_16qam, generate_bpsk, generate_qpsk
from dataset import build_dataset, generate_window


PROJECT_NAME = "Adaptive Wireless Modulation Classification with Short and Long Signal Windows"


def main() -> None:
    """Demonstrate clean constellations, BPSK, and two AWGN levels."""
    bits = [1, 0, 1, 1, 0, 0]
    clean_samples = generate_bpsk(bits)
    seed = 2026
    noisy_0_db = add_awgn(clean_samples, 0, np.random.default_rng(seed))
    noisy_20_db = add_awgn(clean_samples, 20, np.random.default_rng(seed))

    print(PROJECT_NAME)
    print(f"Input bits: {bits}")
    print("Clean I/Q samples:")
    print(clean_samples)
    print("First noisy rows at 0 dB:")
    print(noisy_0_db[:3])
    print("First noisy rows at 20 dB:")
    print(noisy_20_db[:3])
    print(f"Shape: {clean_samples.shape}")

    large_clean = generate_bpsk(np.random.default_rng(seed).integers(0, 2, size=100_000))
    large_clean_before = large_clean.copy()
    for requested_snr, generator in (
        (0, np.random.default_rng(seed)),
        (20, np.random.default_rng(seed)),
    ):
        large_noisy = add_awgn(large_clean, requested_snr, generator)
        measured_snr = 10 * np.log10(
            np.mean(np.sum(large_clean**2, axis=1))
            / np.mean(np.sum((large_noisy - large_clean) ** 2, axis=1))
        )
        print(
            f"Requested SNR: {requested_snr} dB; "
            f"measured SNR: {measured_snr:.2f} dB; "
            f"output shape: {large_noisy.shape}; "
            f"clean input unchanged: {np.array_equal(large_clean, large_clean_before)}"
        )

    print("QPSK constellation:")
    for first_bit in (0, 1):
        for second_bit in (0, 1):
            bit_group = [first_bit, second_bit]
            point = generate_qpsk(bit_group)[0]
            print(f"{bit_group} -> {point}")

    print("16-QAM constellation:")
    for first_bit in (0, 1):
        for second_bit in (0, 1):
            for third_bit in (0, 1):
                for fourth_bit in (0, 1):
                    bit_group = [first_bit, second_bit, third_bit, fourth_bit]
                    point = generate_16qam(bit_group)[0]
                    print(f"{bit_group} -> {point}")

    print("Dataset demo:")
    qpsk_window = generate_window("QPSK", 5, 128, np.random.default_rng(seed))
    print(f"Label: 1; SNR: 5 dB; shape: {qpsk_window.shape}")
    print("First three rows:")
    print(qpsk_window[:3])

    dataset = build_dataset(seed=seed, windows_per_pair=20)
    for split_name, split in dataset.items():
        print(
            f"{split_name}: X={split['X'].shape}, "
            f"X_short={split['X_short'].shape}, "
            f"y={split['y'].shape}, snr_db={split['snr_db'].shape}"
        )
        pairs = {}
        for label, snr_db in zip(split["y"], split["snr_db"]):
            pair = (int(label), int(snr_db))
            pairs[pair] = pairs.get(pair, 0) + 1
        print(f"{split_name} counts per pair: {pairs}")


if __name__ == "__main__":
    main()
