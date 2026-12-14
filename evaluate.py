"""Select the adaptive threshold on validation data and evaluate test data."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from adaptive import adaptive_predict, estimate_macs, predict_model
from dataset import (
    MODULATION_LABELS,
    SNR_VALUES,
    WINDOW_LENGTHS,
    build_dataset,
)
from model import ModulationCNN


CLASS_NAMES = tuple(MODULATION_LABELS)


def _load_checkpoint(path: Path, expected_input_keys):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint["input_key"] not in expected_input_keys:
        raise ValueError(f"{path} has unexpected input_key {checkpoint['input_key']!r}")
    model = ModulationCNN()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def load_full_models(short_path: Path, long_path: Path):
    """Load 32- and 128-sample models, including legacy checkpoint names."""
    short_model, short_checkpoint = _load_checkpoint(short_path, {"X_32", "X_short"})
    long_model, long_checkpoint = _load_checkpoint(long_path, {"X_128", "X"})
    if short_checkpoint["config"] != long_checkpoint["config"]:
        raise ValueError("short and long checkpoints have different configurations")
    config = short_checkpoint["config"]
    required = {"seed", "windows_per_pair", "snr_values", "window_length"}
    if not required.issubset(config) or config["window_length"] != 128:
        raise ValueError("checkpoint configuration cannot reconstruct 128-sample data")
    return short_model, long_model, config


def _thresholds(confidence: np.ndarray) -> list[float]:
    """Include no-fallback, every-fallback, and confidence operating points."""
    values = [0.0, *np.unique(confidence).tolist()]
    values.append(float(np.nextafter(np.max(confidence), np.inf)))
    return sorted(set(float(value) for value in values))


def _counts(short_predictions, long_predictions, labels, fallback):
    """Count correct-to-incorrect and incorrect-to-correct fallback changes."""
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
    """Select the lowest-MAC threshold meeting the validation accuracy target."""
    labels = validation_split["y"]
    short_predictions, confidence = predict_model(
        short_model, validation_split["X_32"], device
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
        rationale = "Lowest estimated MACs within 1 percentage point of always-long validation accuracy."
    else:
        cheaper = [row for row in sweep if row["average_macs"] < estimate_macs(128)]
        if not cheaper:
            raise ValueError("No cheaper validation operating point exists")
        selected = max(cheaper, key=lambda row: (row["accuracy"], -row["average_macs"]))
        rationale = "No point met the tolerance; selected the highest-accuracy cheaper validation point."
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


def classification_metrics(labels, predictions, class_count=3):
    """Return accuracy, per-class precision/recall/F1, and confusion counts."""
    labels = np.asarray(labels, dtype=int)
    predictions = np.asarray(predictions, dtype=int)
    if labels.ndim != 1 or predictions.shape != labels.shape or labels.size == 0:
        raise ValueError("labels and predictions must be nonempty aligned vectors")
    if np.any((labels < 0) | (labels >= class_count)) or np.any(
        (predictions < 0) | (predictions >= class_count)
    ):
        raise ValueError("class indices are outside the configured class range")

    counts = np.zeros((class_count, class_count), dtype=int)
    np.add.at(counts, (labels, predictions), 1)
    true_count = counts.sum(axis=1)
    predicted_count = counts.sum(axis=0)
    true_positive = np.diag(counts)
    precision = np.divide(
        true_positive, predicted_count, out=np.zeros(class_count, dtype=float),
        where=predicted_count != 0,
    )
    recall = np.divide(
        true_positive, true_count, out=np.zeros(class_count, dtype=float),
        where=true_count != 0,
    )
    f1 = np.divide(
        2 * precision * recall, precision + recall,
        out=np.zeros(class_count, dtype=float), where=(precision + recall) != 0,
    )
    normalized = np.divide(
        counts, true_count[:, None], out=np.zeros_like(counts, dtype=float),
        where=true_count[:, None] != 0,
    )
    return {
        "accuracy": float(np.mean(labels == predictions)),
        "per_class": {
            CLASS_NAMES[index]: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(true_count[index]),
            }
            for index in range(class_count)
        },
        "confusion_matrix": {
            "counts": counts.tolist(),
            "normalized": normalized.tolist(),
        },
    }


def _metric_by_snr(labels, predictions, snrs):
    return {
        str(int(snr)): float(np.mean(predictions[snrs == snr] == labels[snrs == snr]))
        for snr in np.unique(snrs)
    }


def _strategy_result(labels, predictions, snrs, confusion_snrs):
    result = classification_metrics(labels, predictions, len(CLASS_NAMES))
    result["accuracy_by_snr"] = _metric_by_snr(labels, predictions, snrs)
    result["confusion_matrices_by_snr"] = {}
    for snr in confusion_snrs:
        selected = snrs == snr
        result["confusion_matrices_by_snr"][str(int(snr))] = (
            classification_metrics(labels[selected], predictions[selected])[
                "confusion_matrix"
            ]
        )
    return result


def evaluate_test(test_split, models, threshold, device):
    """Evaluate every fixed model and the validation-configured adaptive path."""
    labels = test_split["y"]
    snrs = test_split["snr_db"]
    unique_snrs = sorted(np.unique(snrs).tolist())
    confusion_snrs = sorted(
        {unique_snrs[0], unique_snrs[len(unique_snrs) // 2], unique_snrs[-1]}
    )
    predictions = {}
    confidences = {}
    for length in WINDOW_LENGTHS:
        predictions[length], confidences[length] = predict_model(
            models[length], test_split[f"X_{length}"], device
        )

    adaptive = adaptive_predict(models[32], models[128], test_split["X"], threshold, device)
    predictions["adaptive"] = adaptive["predictions"]
    results = {
        str(length): _strategy_result(
            labels, predictions[length], snrs, confusion_snrs
        )
        for length in WINDOW_LENGTHS
    }
    results["adaptive"] = _strategy_result(
        labels, adaptive["predictions"], snrs, confusion_snrs
    )
    results["adaptive"]["fallback_rate"] = float(np.mean(adaptive["fallback"]))
    results["adaptive"]["fallback_rate_by_snr"] = {
        str(int(snr)): float(np.mean(adaptive["fallback"][snrs == snr]))
        for snr in unique_snrs
    }
    rescued, spoiled = _counts(
        adaptive["short_predictions"],
        adaptive["long_predictions"],
        labels,
        adaptive["fallback"],
    )
    results["adaptive"]["rescued_predictions"] = rescued
    results["adaptive"]["spoiled_predictions"] = spoiled
    results["adaptive"]["fallback_count"] = int(np.sum(adaptive["fallback"]))

    long_accuracy_by_snr = results["128"]["accuracy_by_snr"]
    differences = {
        strategy: {
            snr: 100.0 * (accuracy - long_accuracy_by_snr[snr])
            for snr, accuracy in result["accuracy_by_snr"].items()
        }
        for strategy, result in results.items()
    }
    results["adaptive"]["average_macs"] = (
        estimate_macs(32)
        + results["adaptive"]["fallback_rate"] * estimate_macs(128)
    )
    for length in WINDOW_LENGTHS:
        results[str(length)]["window_length"] = length
        results[str(length)]["average_macs"] = estimate_macs(length)
    results["adaptive"]["average_macs"] = float(results["adaptive"]["average_macs"])
    return {
        "test_sample_count": int(len(labels)),
        "class_names": list(CLASS_NAMES),
        "snr_values": [int(snr) for snr in unique_snrs],
        "confusion_matrix_snrs": [int(snr) for snr in confusion_snrs],
        "adaptive_threshold": float(threshold),
        "strategies": results,
        "accuracy_difference_pp_vs_128": differences,
    }


def _write_csv(path: Path, fieldnames, rows):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_artifacts(result, sweep, models, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "test_metrics.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output_dir / "adaptive_validation.json").write_text(
        json.dumps({"sweep": sweep, "decision": result["adaptive_decision"]},
                   indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    snrs = result["snr_values"]
    metrics_rows = []
    class_rows = []
    confusion_rows = []
    complexity_rows = []
    long_accuracy = result["strategies"]["128"]["accuracy"]
    for strategy, metrics in result["strategies"].items():
        metrics_rows.append({
            "strategy": strategy,
            "scope": "overall",
            "snr_db": "",
            "accuracy": metrics["accuracy"],
            "difference_pp_vs_128": 100 * (metrics["accuracy"] - long_accuracy),
            "fallback_rate": metrics.get("fallback_rate", ""),
        })
        for snr in snrs:
            metrics_rows.append({
                "strategy": strategy,
                "scope": "snr",
                "snr_db": snr,
                "accuracy": metrics["accuracy_by_snr"][str(snr)],
                "difference_pp_vs_128": result["accuracy_difference_pp_vs_128"][
                    strategy
                ][str(snr)],
                "fallback_rate": metrics.get("fallback_rate_by_snr", {}).get(
                    str(snr), ""
                ),
            })
        for class_name, class_metrics in metrics["per_class"].items():
            class_rows.append({
                "strategy": strategy,
                "class": class_name,
                **class_metrics,
            })
        for snr, matrix in metrics["confusion_matrices_by_snr"].items():
            for true_index, row in enumerate(matrix["counts"]):
                for predicted_index, count in enumerate(row):
                    confusion_rows.append({
                        "strategy": strategy,
                        "snr_db": snr,
                        "true_class": CLASS_NAMES[true_index],
                        "predicted_class": CLASS_NAMES[predicted_index],
                        "count": count,
                        "normalized": matrix["normalized"][true_index][predicted_index],
                    })
        if strategy == "adaptive":
            parameters = sum(
                parameter.numel()
                for length in (32, 128)
                for parameter in models[length].parameters()
            )
            macs = metrics["average_macs"]
        else:
            length = int(strategy)
            parameters = sum(
                parameter.numel() for parameter in models[length].parameters()
            )
            macs = estimate_macs(length)
        complexity_rows.append({
            "strategy": strategy,
            "parameters": parameters,
            "macs_per_inference": macs if strategy != "adaptive" else "",
            "average_macs": macs,
            "fallback_rate": metrics.get("fallback_rate", ""),
        })

    _write_csv(
        output_dir / "metrics.csv",
        ["strategy", "scope", "snr_db", "accuracy", "difference_pp_vs_128", "fallback_rate"],
        metrics_rows,
    )
    _write_csv(
        output_dir / "per_class_metrics.csv",
        ["strategy", "class", "precision", "recall", "f1", "support"],
        class_rows,
    )
    _write_csv(
        output_dir / "confusion_matrices.csv",
        ["strategy", "snr_db", "true_class", "predicted_class", "count", "normalized"],
        confusion_rows,
    )
    _write_csv(
        output_dir / "complexity.csv",
        ["strategy", "parameters", "macs_per_inference", "average_macs", "fallback_rate"],
        complexity_rows,
    )
    _write_csv(
        output_dir / "adaptive_validation_sweep.csv",
        ["threshold", "accuracy", "fallback_rate", "average_macs",
         "rescued_predictions", "spoiled_predictions", "fallback_count"],
        sweep,
    )
    _write_figures(result, sweep, output_dir)


def _write_figures(result, sweep, output_dir):
    """Save test accuracy, test differences, validation tradeoff, and confusion plots."""
    strategies = result["strategies"]
    snrs = result["snr_values"]
    plt.figure(figsize=(8, 5))
    for strategy, metrics in strategies.items():
        plt.plot(
            snrs,
            [metrics["accuracy_by_snr"][str(snr)] for snr in snrs],
            marker="o",
            label=strategy,
        )
    plt.xlabel("SNR (dB)")
    plt.ylabel("Held-out test accuracy")
    plt.title("Test accuracy by SNR")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "test_accuracy_vs_snr.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    for strategy, values in result["accuracy_difference_pp_vs_128"].items():
        plt.plot(
            snrs,
            [values[str(snr)] for snr in snrs],
            marker="o",
            label=strategy,
        )
    plt.axhline(0, color="black", linewidth=0.8)
    plt.xlabel("SNR (dB)")
    plt.ylabel("Accuracy difference vs 128 samples (percentage points)")
    plt.title("Held-out test accuracy difference by SNR")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "accuracy_difference_vs_128.png", dpi=150)
    plt.close()

    plt.figure(figsize=(7, 5))
    plt.plot(
        [row["average_macs"] for row in sweep],
        [row["accuracy"] for row in sweep],
        ".-",
    )
    plt.xlabel("Estimated average MACs")
    plt.ylabel("Validation accuracy")
    plt.title("Validation accuracy vs. estimated MACs")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_dir / "adaptive_validation_tradeoff.png", dpi=150)
    plt.close()

    confusion_snrs = result["confusion_matrix_snrs"]
    for matrix_kind in ("counts", "normalized"):
        figure, axes = plt.subplots(
            len(strategies),
            len(confusion_snrs),
            figsize=(4 * len(confusion_snrs), 3.2 * len(strategies)),
            squeeze=False,
        )
        for row_index, (strategy, metrics) in enumerate(strategies.items()):
            for column_index, snr in enumerate(confusion_snrs):
                matrix = np.asarray(
                    metrics["confusion_matrices_by_snr"][str(snr)][matrix_kind]
                )
                axis = axes[row_index, column_index]
                image = axis.imshow(matrix, cmap="Blues", vmin=0)
                for i in range(matrix.shape[0]):
                    for j in range(matrix.shape[1]):
                        label = f"{matrix[i, j]:.2f}" if matrix_kind == "normalized" else str(int(matrix[i, j]))
                        axis.text(j, i, label, ha="center", va="center")
                axis.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=35)
                axis.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
                axis.set_xlabel("Predicted")
                axis.set_ylabel("True")
                axis.set_title(f"{strategy}, {snr} dB")
                figure.colorbar(image, ax=axis, fraction=0.046)
        figure.tight_layout()
        figure.savefig(output_dir / f"confusion_matrices_{matrix_kind}.png", dpi=150)
        plt.close(figure)


def evaluate_checkpoint_dir(checkpoint_dir: Path, output_dir: Path, device=None):
    """Rebuild the deterministic dataset and evaluate saved fixed-model checkpoints."""
    device = device or torch.device("cpu")
    models = {}
    common_config = None
    for length in WINDOW_LENGTHS:
        model, checkpoint = _load_checkpoint(
            checkpoint_dir / f"model_{length}_best.pt", {f"X_{length}"}
        )
        if common_config is None:
            common_config = checkpoint["config"]
        elif checkpoint["config"] != common_config:
            raise ValueError("fixed-window checkpoints have different configurations")
        models[length] = model.to(device)

    required = {"seed", "windows_per_pair", "snr_values", "window_length"}
    if not required.issubset(common_config) or common_config["window_length"] != 128:
        raise ValueError("checkpoint configuration cannot reconstruct shared windows")
    dataset = build_dataset(
        seed=common_config["seed"],
        windows_per_pair=common_config["windows_per_pair"],
        snr_values=tuple(common_config["snr_values"]),
        window_length=common_config["window_length"],
    )
    sweep, decision = select_threshold(
        dataset["validation"], models[32], models[128], device
    )
    result = evaluate_test(
        dataset["test"],
        models,
        decision["selected"]["threshold"],
        device,
    )
    result["adaptive_decision"] = decision
    result["parameters"] = {
        str(length): int(sum(parameter.numel() for parameter in models[length].parameters()))
        for length in WINDOW_LENGTHS
    }
    result["macs"] = {
        str(length): int(estimate_macs(length)) for length in WINDOW_LENGTHS
    }
    result["strategies"]["adaptive"]["parameters"] = (
        result["parameters"]["32"] + result["parameters"]["128"]
    )
    result["adaptive_decision"]["validation_sweep_count"] = len(sweep)
    _write_artifacts(result, sweep, models, output_dir)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--output-dir", type=Path, default=Path("evaluation"))
    args = parser.parse_args()
    result = evaluate_checkpoint_dir(args.checkpoint_dir, args.output_dir)
    print(json.dumps(result, indent=2, sort_keys=True))
    print(f"outputs: {args.output_dir}")


if __name__ == "__main__":
    main()
