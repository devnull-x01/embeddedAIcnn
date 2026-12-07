"""Select an adaptive confidence threshold and evaluate held-out test data."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from adaptive import adaptive_predict, estimate_macs, predict_model
from dataset import build_dataset
from model import ModulationCNN


def _load_checkpoint(path: Path, expected_input_key: str):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint["input_key"] != expected_input_key:
        raise ValueError(f"{path} has input_key {checkpoint['input_key']!r}")
    model = ModulationCNN()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def load_full_models(short_path: Path, long_path: Path):
    """Load both models and require matching dataset configuration."""
    short_model, short_checkpoint = _load_checkpoint(short_path, "X_short")
    long_model, long_checkpoint = _load_checkpoint(long_path, "X")
    if short_checkpoint["config"] != long_checkpoint["config"]:
        raise ValueError("short and long checkpoints have different configurations")
    config = short_checkpoint["config"]
    required = {"seed", "windows_per_pair", "snr_values", "window_length"}
    if not required.issubset(config):
        raise ValueError("checkpoint configuration cannot reconstruct the dataset")
    if config["window_length"] != 128:
        raise ValueError("full evaluation requires 128-sample checkpoint settings")
    if short_model.features[0].in_channels != 2 or long_model.features[0].in_channels != 2:
        raise ValueError("checkpoints must accept I/Q inputs with two channels")
    return short_model, long_model, config


def _thresholds(confidence: np.ndarray) -> list[float]:
    """Include no-fallback, every-fallback, and confidence operating points."""
    values = [0.0, *np.unique(confidence).tolist()]
    values.append(float(np.nextafter(np.max(confidence), np.inf)))
    return sorted(set(float(value) for value in values))


def _counts(short_predictions, long_predictions, labels, fallback):
    """Count rescued and spoiled rows among fallback decisions."""
    rescued = int(
        np.sum(
            fallback
            & (short_predictions != labels)
            & (long_predictions == labels)
        )
    )
    spoiled = int(
        np.sum(
            fallback
            & (short_predictions == labels)
            & (long_predictions != labels)
        )
    )
    return rescued, spoiled


def _metrics(short_predictions, long_predictions, labels, fallback, threshold):
    """Calculate one adaptive operating point from cached predictions."""
    predictions = np.where(fallback, long_predictions, short_predictions)
    rescued, spoiled = _counts(
        short_predictions, long_predictions, labels, fallback
    )
    fallback_rate = float(np.mean(fallback))
    return {
        "threshold": float(threshold),
        "accuracy": float(np.mean(predictions == labels)),
        "fallback_rate": fallback_rate,
        "average_macs": estimate_macs(32) + fallback_rate * estimate_macs(128),
        "rescued_predictions": rescued,
        "spoiled_predictions": spoiled,
        "fallback_count": int(np.sum(fallback)),
    }


def select_threshold(validation_split, short_model, long_model, device):
    """Sweep validation confidence thresholds and select the lowest-cost point."""
    labels = validation_split["y"]
    short_predictions, confidence = predict_model(
        short_model, validation_split["X_short"], device
    )
    long_predictions, _ = predict_model(long_model, validation_split["X"], device)
    always_long_accuracy = float(np.mean(long_predictions == labels))
    sweep = []
    for threshold in _thresholds(confidence):
        fallback = confidence < threshold
        sweep.append(
            _metrics(
                short_predictions,
                long_predictions,
                labels,
                fallback,
                threshold,
            )
        )

    tolerance = 0.01
    eligible = [
        row
        for row in sweep
        if row["accuracy"] >= always_long_accuracy - tolerance
        and row["average_macs"] < estimate_macs(128)
    ]
    exploratory = False
    if eligible:
        selected = min(
            eligible,
            key=lambda row: (row["average_macs"], -row["accuracy"]),
        )
        rationale = "Lowest estimated MACs within 1 percentage point of always-long accuracy."
    else:
        cheaper = [row for row in sweep if row["average_macs"] < estimate_macs(128)]
        if not cheaper:
            raise ValueError("No cheaper validation operating point exists")
        selected = max(cheaper, key=lambda row: (row["accuracy"], -row["average_macs"]))
        rationale = "No point met the tolerance; selected highest-accuracy cheaper point for exploration."
        exploratory = True
    decision = {
        "selected": selected,
        "always_long_accuracy": always_long_accuracy,
        "tolerance": tolerance,
        "always_short_macs": estimate_macs(32),
        "always_long_macs": estimate_macs(128),
        "rationale": rationale,
        "exploratory": exploratory,
    }
    return sweep, decision


def _strategy_result(predictions, labels, snrs):
    """Return overall and per-SNR accuracy."""
    by_snr = {
        str(int(snr)): float(np.mean(predictions[snrs == snr] == labels[snrs == snr]))
        for snr in np.unique(snrs)
    }
    return {
        "accuracy": float(np.mean(predictions == labels)),
        "accuracy_by_snr": by_snr,
    }


def evaluate_test(test_split, short_model, long_model, threshold, device):
    """Evaluate all strategies through the fixed test threshold."""
    labels = test_split["y"]
    snrs = test_split["snr_db"]
    short_predictions, _ = predict_model(short_model, test_split["X_short"], device)
    long_predictions, _ = predict_model(long_model, test_split["X"], device)
    adaptive = adaptive_predict(
        short_model, long_model, test_split["X"], threshold, device
    )
    results = {
        "always_short": _strategy_result(short_predictions, labels, snrs),
        "always_long": _strategy_result(long_predictions, labels, snrs),
        "adaptive": _strategy_result(adaptive["predictions"], labels, snrs),
    }
    fallback = adaptive["fallback"]
    results["always_short"]["average_macs"] = estimate_macs(32)
    results["always_long"]["average_macs"] = estimate_macs(128)
    results["adaptive"]["average_macs"] = estimate_macs(32) + np.mean(fallback) * estimate_macs(128)
    results["adaptive"]["fallback_rate"] = float(np.mean(fallback))
    results["adaptive"]["fallback_rate_by_snr"] = {
        str(int(snr)): float(np.mean(fallback[snrs == snr]))
        for snr in np.unique(snrs)
    }
    rescued, spoiled = _counts(
        adaptive["short_predictions"],
        adaptive["long_predictions"],
        labels,
        fallback,
    )
    results["adaptive"]["rescued_predictions"] = rescued
    results["adaptive"]["spoiled_predictions"] = spoiled
    return results


def _write_figures(sweep, test_results, output_dir):
    """Write the two requested labeled figures."""
    plt.figure()
    plt.plot([row["average_macs"] for row in sweep], [row["accuracy"] for row in sweep], ".-")
    plt.xlabel("Estimated average MACs")
    plt.ylabel("Validation accuracy")
    plt.title("Validation accuracy versus estimated average MACs")
    plt.grid(True)
    plt.savefig(output_dir / "validation_accuracy_vs_macs.png", dpi=150, bbox_inches="tight")
    plt.close()

    snrs = sorted(int(snr) for snr in test_results["always_short"]["accuracy_by_snr"])
    plt.figure()
    for name in ("always_short", "always_long", "adaptive"):
        values = [test_results[name]["accuracy_by_snr"][str(snr)] for snr in snrs]
        plt.plot(snrs, values, "o-", label=name)
    plt.xlabel("SNR (dB)")
    plt.ylabel("Test accuracy")
    plt.title("Test accuracy versus SNR")
    plt.legend()
    plt.grid(True)
    plt.savefig(output_dir / "test_accuracy_vs_snr.png", dpi=150, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--short-checkpoint", type=Path, default=Path("checkpoints_full_seed2026/X_short_best.pt"))
    parser.add_argument("--long-checkpoint", type=Path, default=Path("checkpoints_full_seed2026/X_best.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("adaptive_results_seed2026"))
    args = parser.parse_args()

    short_model, long_model, config = load_full_models(
        args.short_checkpoint, args.long_checkpoint
    )
    dataset = build_dataset(
        seed=config["seed"],
        windows_per_pair=config["windows_per_pair"],
        snr_values=tuple(config["snr_values"]),
        window_length=config["window_length"],
    )
    device = torch.device("cpu")
    sweep, decision = select_threshold(
        dataset["validation"], short_model, long_model, device
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "validation_sweep.json").write_text(json.dumps(sweep, indent=2))
    (args.output_dir / "threshold_decision.json").write_text(json.dumps(decision, indent=2))
    test_results = evaluate_test(
        dataset["test"],
        short_model,
        long_model,
        decision["selected"]["threshold"],
        device,
    )
    (args.output_dir / "test_results.json").write_text(json.dumps(test_results, indent=2))
    _write_figures(sweep, test_results, args.output_dir)
    print(f"selected threshold: {decision['selected']['threshold']:.8f}")
    print(f"threshold rationale: {decision['rationale']}")
    print(json.dumps(test_results, indent=2))
    print(f"outputs: {args.output_dir}")


if __name__ == "__main__":
    main()
