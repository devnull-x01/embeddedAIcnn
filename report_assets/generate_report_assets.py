"""Generate handoff tables, figures, and findings from a saved experiment run."""

import argparse
import csv
import json
import math
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from adaptive import adaptive_predict, predict_model
from dataset import MODULATION_LABELS, WINDOW_LENGTHS, _split_count, build_dataset
from model import ModulationCNN


DEFAULT_RUN = PROJECT_ROOT / "results/run_20261214T095022.376859Z"
CLASS_NAMES = tuple(MODULATION_LABELS)
STRATEGIES = tuple(str(length) for length in WINDOW_LENGTHS) + ("adaptive",)
BOOTSTRAP_RESAMPLES = 20_000
WILSON_Z = 1.959963984540054


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def load_models(run_dir):
    models = {}
    configs = []
    for length in WINDOW_LENGTHS:
        checkpoint = torch.load(
            run_dir / "checkpoints" / f"model_{length}_best.pt",
            map_location="cpu",
            weights_only=False,
        )
        configs.append(checkpoint["config"])
        model = ModulationCNN()
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        models[length] = model
    if any(config != configs[0] for config in configs[1:]):
        raise ValueError("Saved checkpoints do not share one configuration")
    return models, configs[0]


def wilson_interval(correct, sample_count):
    proportion = correct / sample_count
    z_squared = WILSON_Z**2
    denominator = 1 + z_squared / sample_count
    center = (proportion + z_squared / (2 * sample_count)) / denominator
    radius = (
        WILSON_Z
        * math.sqrt(
            proportion * (1 - proportion) / sample_count
            + z_squared / (4 * sample_count**2)
        )
        / denominator
    )
    return max(0.0, center - radius), min(1.0, center + radius)


def paired_bootstrap_interval(prediction, baseline, labels, strata, seed):
    """Stratified paired bootstrap CI for an accuracy difference, in pp."""
    rng = np.random.default_rng(seed)
    sample_count = 0
    point_difference = 0
    bootstrap_totals = np.zeros(BOOTSTRAP_RESAMPLES, dtype=np.int64)
    for mask in strata:
        delta = (prediction[mask] == labels[mask]).astype(np.int8) - (
            baseline[mask] == labels[mask]
        ).astype(np.int8)
        sample_count += len(delta)
        point_difference += int(delta.sum())
        categories = np.array(
            [
                np.count_nonzero(delta == 1),
                np.count_nonzero(delta == -1),
                np.count_nonzero(delta == 0),
            ],
            dtype=float,
        ) / len(delta)
        draws = rng.multinomial(len(delta), categories, size=BOOTSTRAP_RESAMPLES)
        bootstrap_totals += draws[:, 0] - draws[:, 1]
    point = 100.0 * point_difference / sample_count
    bounds = np.quantile(
        100.0 * bootstrap_totals / sample_count, [0.025, 0.975]
    )
    return point, (float(bounds[0]), float(bounds[1]))


def format_percent(value):
    return f"{100 * float(value):.2f}%"


def format_interval(interval):
    return f"[{100 * interval[0]:.2f}%, {100 * interval[1]:.2f}%]"


def format_pp(value):
    return f"{float(value):+.2f}"


def markdown_table(headers, rows):
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    return "\n".join(lines)


def write_results_tables(out_dir, run_dir, test_json):
    evaluation_dir = run_dir / "evaluation"
    evaluation_ref = (
        evaluation_dir.relative_to(PROJECT_ROOT).as_posix()
    )
    metric_rows = read_csv(evaluation_dir / "metrics.csv")
    class_rows = read_csv(evaluation_dir / "per_class_metrics.csv")
    complexity_rows = read_csv(evaluation_dir / "complexity.csv")

    accuracy_rows = []
    for row in metric_rows:
        scope = "Overall" if row["scope"] == "overall" else f'{row["snr_db"]} dB'
        fallback = (
            "N/A"
            if row["fallback_rate"] == ""
            else format_percent(float(row["fallback_rate"]))
        )
        accuracy_rows.append(
            [
                row["strategy"],
                scope,
                format_percent(float(row["accuracy"])),
                format_pp(row["difference_pp_vs_128"]),
                fallback,
            ]
        )

    per_class_rows = [
        [
            row["strategy"],
            row["class"],
            format_percent(float(row["precision"])),
            format_percent(float(row["recall"])),
            format_percent(float(row["f1"])),
            row["support"],
        ]
        for row in class_rows
    ]
    complexity_table_rows = []
    for row in complexity_rows:
        fallback = (
            "N/A"
            if row["fallback_rate"] == ""
            else format_percent(float(row["fallback_rate"]))
        )
        per_inference = (
            "N/A"
            if row["macs_per_inference"] == ""
            else f'{int(float(row["macs_per_inference"])):,}'
        )
        complexity_table_rows.append(
            [
                row["strategy"],
                f'{int(row["parameters"]):,}',
                per_inference,
                f'{float(row["average_macs"]):,.2f}',
                fallback,
            ]
        )

    notes = [
        "# Results tables",
        "",
        f"Source run: `{run_dir.relative_to(PROJECT_ROOT).as_posix()}`.",
        f"Test set: {test_json['test_sample_count']:,} samples. Accuracy and "
        "differences are from the held-out test set; differences are percentage "
        "points (pp) against the 128-sample model.",
        "",
        "## Accuracy by SNR and difference from 128 samples",
        "",
        markdown_table(
            ["Strategy", "Scope", "Accuracy", "Difference (pp)", "Fallback rate"],
            accuracy_rows,
        ),
        "",
        "## Per-class precision, recall, and F1",
        "",
        markdown_table(
            ["Strategy", "Class", "Precision", "Recall", "F1", "Support"],
            per_class_rows,
        ),
        "",
        "## Parameters and compute",
        "",
        markdown_table(
            [
                "Strategy",
                "Parameters",
                "MACs / inference",
                "Average MACs",
                "Test fallback rate",
            ],
            complexity_table_rows,
        ),
        "",
        "MAC counts cover convolutional and linear multiply-accumulates from "
        "`adaptive.py`; adaptive average MACs are short-model MACs plus the "
        "observed test fallback rate times 128-sample model MACs. Fallback rate "
        "is reported, not used to select the threshold.",
        "",
        f"Source files: `../{evaluation_ref}/metrics.csv`, "
        f"`../{evaluation_ref}/per_class_metrics.csv`, "
        f"`../{evaluation_ref}/complexity.csv`, and "
        f"`../{evaluation_ref}/test_metrics.json`.",
        "",
    ]
    (out_dir / "results_tables.md").write_text("\n".join(notes), encoding="utf-8")


def draw_accuracy_vs_snr(out_dir, correctness, snrs, test_snrs):
    figure, axis = plt.subplots(figsize=(9, 5.5))
    for strategy in STRATEGIES:
        values = []
        lower = []
        upper = []
        for snr in snrs:
            mask = test_snrs == snr
            n = int(mask.sum())
            correct = int(correctness[strategy][mask].sum())
            estimate = correct / n
            ci = wilson_interval(correct, n)
            values.append(estimate)
            lower.append(estimate - ci[0])
            upper.append(ci[1] - estimate)
        axis.errorbar(
            snrs,
            values,
            yerr=np.asarray([lower, upper]),
            marker="o",
            capsize=2,
            label=strategy,
        )
    axis.set(
        xlabel="SNR (dB)",
        ylabel="Held-out test accuracy",
        title="Test accuracy vs. SNR (95% Wilson intervals)",
        ylim=(0, 1.02),
    )
    axis.set_xticks(snrs)
    axis.grid(True, alpha=0.3)
    axis.legend(title="Strategy", ncol=2)
    figure.tight_layout()
    figure.savefig(out_dir / "figures" / "accuracy_vs_snr.png", dpi=300)
    plt.close(figure)


def draw_accuracy_vs_macs(out_dir, complexity_rows, correctness, labels):
    complexity = {row["strategy"]: row for row in complexity_rows}
    figure, axis = plt.subplots(figsize=(8, 5.5))
    for strategy in STRATEGIES:
        n = len(labels)
        correct = int(correctness[strategy].sum())
        estimate = correct / n
        ci = wilson_interval(correct, n)
        average_macs = float(complexity[strategy]["average_macs"])
        axis.errorbar(
            average_macs,
            estimate,
            yerr=[[estimate - ci[0]], [ci[1] - estimate]],
            marker="o",
            capsize=4,
            label=strategy,
        )
        offsets = {
            "16": (5, 6),
            "32": (5, 6),
            "64": (5, 6),
            "adaptive": (-8, -15),
            "128": (5, 6),
        }
        axis.annotate(
            strategy,
            (average_macs, estimate),
            xytext=offsets[strategy],
            textcoords="offset points",
            ha="right" if strategy == "adaptive" else "left",
        )
    axis.set_xscale("log")
    axis.set(
        xlabel="Average estimated MACs per test inference (log scale)",
        ylabel="Held-out test accuracy",
        title="Test accuracy vs. average compute (95% Wilson intervals)",
        ylim=(0, 1.02),
    )
    axis.grid(True, which="both", alpha=0.3)
    figure.tight_layout()
    figure.savefig(out_dir / "figures" / "accuracy_vs_macs.png", dpi=300)
    plt.close(figure)


def draw_confusion_figures(
    out_dir, snr_grid, confusion_snrs, test_snrs, predictions, labels
):
    snr_names = {
        confusion_snrs[0]: "low",
        confusion_snrs[len(confusion_snrs) // 2]: "middle",
        confusion_snrs[-1]: "high",
    }
    for snr, level in snr_names.items():
        if snr not in snr_grid:
            raise ValueError(f"Confusion-matrix SNR {snr} is not in the run grid")
        mask = test_snrs == snr
        figure, axes = plt.subplots(
            len(STRATEGIES), 1, figsize=(8, 3.2 * len(STRATEGIES)), squeeze=False
        )
        for row_index, strategy in enumerate(STRATEGIES):
            selected_labels = labels[mask]
            selected_predictions = predictions[strategy][mask]
            counts = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=int)
            np.add.at(counts, (selected_labels, selected_predictions), 1)
            row_totals = counts.sum(axis=1, keepdims=True)
            normalized = np.divide(
                counts,
                row_totals,
                out=np.zeros_like(counts, dtype=float),
                where=row_totals != 0,
            )
            axis = axes[row_index, 0]
            image = axis.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
            for true_index in range(len(CLASS_NAMES)):
                for predicted_index in range(len(CLASS_NAMES)):
                    axis.text(
                        predicted_index,
                        true_index,
                        f"{normalized[true_index, predicted_index]:.2f}\n"
                        f"n={counts[true_index, predicted_index]}",
                        ha="center",
                        va="center",
                        fontsize=9,
                    )
            axis.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=20)
            axis.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
            axis.set_xlabel("Predicted class")
            axis.set_ylabel("True class")
            axis.set_title(f"{strategy}, {snr} dB")
            figure.colorbar(image, ax=axis, fraction=0.035, pad=0.03)
        figure.suptitle(f"{level.capitalize()} SNR confusion matrices ({snr} dB)")
        figure.tight_layout()
        figure.savefig(
            out_dir / "figures" / f"confusion_{level}_snr.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(figure)


def architecture_description():
    model = ModulationCNN()
    convolutions = [
        module for module in model.modules() if isinstance(module, torch.nn.Conv1d)
    ]
    linears = [
        module for module in model.modules() if isinstance(module, torch.nn.Linear)
    ]
    pieces = [
        "Conv1d("
        f"{layer.in_channels}->{layer.out_channels}, kernel={layer.kernel_size[0]}, "
        f"padding={layer.padding[0]})"
        for layer in convolutions
    ]
    pieces.extend(
        f"Linear({layer.in_features}->{layer.out_features})" for layer in linears
    )
    return (
        ", ".join(pieces)
        + "; ReLU after each convolution, temporal mean pooling, then the classifier"
    )


def write_facts(out_dir, run_dir, config, manifest, models, test_json, threshold):
    run_ref = run_dir.relative_to(PROJECT_ROOT).as_posix()
    train_count, validation_count, test_count = _split_count(
        config["windows_per_pair"]
    )
    pair_count = len(MODULATION_LABELS) * len(config["snr_values"])
    split_totals = {
        "train": train_count * pair_count,
        "validation": validation_count * pair_count,
        "test": test_count * pair_count,
    }
    versions = manifest.get("runtime_environment", {})
    version_rows = [
        [name, versions.get(name, "UNKNOWN")]
        for name in ("python", "numpy", "torch", "matplotlib")
    ]
    version_rows.append(
        [
            "pytest (handoff verification)",
            f"{pytest.__version__}; not captured in run",
        ]
    )
    sources = {
        "Run configuration and saved seed": f"`../{run_ref}/config.json`, `../{run_ref}/run_manifest.json`",
        "Modulation labels, SNR grid, split and shared prefixes": "`../dataset.py`",
        "Constellation mappings and AWGN generation": "`../signals.py`, `../dataset.py`",
        "Architecture": "`../model.py`",
        "Training procedure and checkpoint selection": "`../train.py`",
        "Adaptive rule and MAC estimator": "`../adaptive.py`, `../evaluate.py`",
        "Validation threshold selection and test evaluation": f"`../evaluate.py`, `../{run_ref}/evaluation/adaptive_validation.json`, `../{run_ref}/evaluation/test_metrics.json`",
        "Saved evaluation artifact values": f"`../{run_ref}/evaluation/*.csv` and `../{run_ref}/evaluation/test_metrics.json`",
    }
    source_lines = "\n".join(f"- {name}: {source}" for name, source in sources.items())
    facts = [
        "# Run facts",
        "",
        f"Timestamped run: `{run_dir.name}`.",
        f"Run commit: `{manifest.get('commit_hash', 'UNKNOWN')}`.",
        "",
        "## Data generation",
        "",
        f"- Input: raw I/Q samples; each generated realization has "
        f"{config['window_length']} samples and is used to form exact prefixes "
        f"of lengths {', '.join(map(str, config['window_lengths']))}.",
        f"- Modulations/classes: {', '.join(MODULATION_LABELS)}.",
        "- Constellations: BPSK maps bit 0/1 to I=+1/-1 and Q=0; QPSK maps "
        "bit pairs to I/Q signs at 1/sqrt(2); 16-QAM uses levels "
        "[-3, -1, 3, 1]/sqrt(10) for each axis in the implementation's bit order.",
        f"- Samples per class/SNR pair: {config['windows_per_pair']:,}.",
        f"- SNR grid (dB): {', '.join(map(str, config['snr_values']))}.",
        "- Noise: AWGN, generated per realization using measured mean I/Q signal "
        "power and the requested SNR; independent Gaussian noise is added to I "
        "and Q with standard deviation sqrt(noise_power / 2).",
        "- Splitting is performed on full 128-sample realizations before prefix "
        "creation; realization identifiers do not cross splits.",
        f"- Per class/SNR pair split: {train_count:,} train, "
        f"{validation_count:,} validation, {test_count:,} test.",
        f"- Total split sizes: {split_totals['train']:,} train, "
        f"{split_totals['validation']:,} validation, "
        f"{split_totals['test']:,} test; saved test metrics report "
        f"{test_json['test_sample_count']:,} test samples.",
        f"- Seed: {config['seed']} (NumPy `default_rng` data generation and "
        "PyTorch training).",
        "",
        "## Model and training",
        "",
        f"- Architecture: {architecture_description()}.",
        f"- Fixed input lengths: {', '.join(map(str, config['window_lengths']))}; "
        f"parameters per fixed model: "
        f"{sum(parameter.numel() for parameter in models[128].parameters()):,}.",
        f"- Optimizer: {config['optimizer']}; loss: {config['loss']}; "
        f"learning rate: {config['learning_rate']}; batch size: "
        f"{config['batch_size']}; epochs: {config['epochs']}.",
        "- Best checkpoint is selected by validation accuracy.",
        "",
        "## Adaptive rule and compute",
        "",
        "- Run rule: always infer with the 32-sample model; if maximum softmax "
        "confidence is below the selected threshold, use the 128-sample model.",
        f"- Threshold: {threshold:.12f}; selected using validation only, with "
        "the lowest-MAC operating point within 1 percentage point of the "
        "always-128 validation accuracy.",
        f"- Selected validation accuracy: "
        f"{format_percent(test_json['adaptive_decision']['selected']['accuracy'])}; "
        f"always-128 validation accuracy: "
        f"{format_percent(test_json['adaptive_decision']['always_long_accuracy'])}.",
        f"- Test fallback rate: "
        f"{format_percent(test_json['strategies']['adaptive']['fallback_rate'])}; "
        f"this is descriptive and was not used to select the threshold.",
        "- MAC counts include convolutional and linear multiply-accumulates; "
        "activation, pooling, softmax, and memory-transfer operations are not "
        "counted. Adaptive test average MACs are computed from the observed "
        "test fallback rate.",
        "",
        "## Software and hardware",
        "",
        markdown_table(["Component", "Version / value"], version_rows),
        "",
        "- Configured run device: "
        f"{config.get('device', 'UNKNOWN')}. Exact CPU model, host hardware, "
        "and operating system: **UNKNOWN** (not captured in the run manifest).",
        "- pytest version is shown for handoff verification only; it was not "
        "captured as part of the timestamped run.",
        "",
        "## Sources",
        "",
        source_lines,
        "",
    ]
    (out_dir / "facts.md").write_text("\n".join(facts), encoding="utf-8")


def write_findings(out_dir, run_dir, predictions, labels, snrs):
    snr_values = sorted(np.unique(snrs).tolist())
    masks = {snr: snrs == snr for snr in snr_values}
    all_strata = [masks[snr] for snr in snr_values]
    scope_rows = []
    inconclusive = []
    seed = 2026

    for strategy in STRATEGIES:
        accuracy_vector = predictions[strategy] == labels
        overall_correct = int(accuracy_vector.sum())
        ci = wilson_interval(overall_correct, len(labels))
        baseline = predictions["128"]
        point, delta_ci = paired_bootstrap_interval(
            predictions[strategy], baseline, labels, all_strata, seed
        )
        seed += 1
        scope_rows.append(
            [
                strategy,
                "Overall",
                format_percent(accuracy_vector.mean()),
                format_interval(ci),
                "N/A" if strategy == "128" else format_pp(point),
                "N/A"
                if strategy == "128"
                else f"[{delta_ci[0]:+.2f}, {delta_ci[1]:+.2f}]",
                "Baseline"
                if strategy == "128"
                else (
                    "CI excludes 0; exploratory"
                    if delta_ci[0] > 0 or delta_ci[1] < 0
                    else "Too small/unresolved"
                ),
            ]
        )
        if strategy != "128" and delta_ci[0] <= 0 <= delta_ci[1]:
            inconclusive.append(f"{strategy} overall")

        for snr in snr_values:
            mask = masks[snr]
            n = int(mask.sum())
            correct = int(accuracy_vector[mask].sum())
            accuracy_ci = wilson_interval(correct, n)
            difference, paired_ci = paired_bootstrap_interval(
                predictions[strategy],
                baseline,
                labels,
                [mask],
                seed,
            )
            seed += 1
            conclusion = (
                "Baseline"
                if strategy == "128"
                else (
                    "CI excludes 0; exploratory"
                    if paired_ci[0] > 0 or paired_ci[1] < 0
                    else "Too small/unresolved"
                )
            )
            scope_rows.append(
                [
                    strategy,
                    f"{snr:g} dB",
                    format_percent(correct / n),
                    format_interval(accuracy_ci),
                    "N/A" if strategy == "128" else format_pp(difference),
                    "N/A"
                    if strategy == "128"
                    else f"[{paired_ci[0]:+.2f}, {paired_ci[1]:+.2f}]",
                    conclusion,
                ]
            )
            if strategy != "128" and paired_ci[0] <= 0 <= paired_ci[1]:
                inconclusive.append(f"{strategy} at {snr} dB")

    confusion_rows = []
    for strategy in STRATEGIES:
        for snr in snr_values:
            mask = masks[snr]
            matrix = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=int)
            np.add.at(matrix, (labels[mask], predictions[strategy][mask]), 1)
            pairs = []
            for true_index, true_class in enumerate(CLASS_NAMES):
                for predicted_index, predicted_class in enumerate(CLASS_NAMES):
                    if true_index == predicted_index:
                        continue
                    count = int(matrix[true_index, predicted_index])
                    if count:
                        percent = 100 * count / int(matrix[true_index].sum())
                        pairs.append(
                            f"{true_class}->{predicted_class}: {count} "
                            f"({percent:.1f}%)"
                        )
            confusion_rows.append(
                [strategy, f"{snr:g} dB", "; ".join(pairs) if pairs else "None"]
            )

    inconclusive_text = (
        ", ".join(inconclusive) if inconclusive else "None by this criterion."
    )
    content = [
        "# Findings",
        "",
        f"Source run: `{run_dir.relative_to(PROJECT_ROOT).as_posix()}`. "
        f"Predictions were regenerated from the saved checkpoints and the "
        f"configured deterministic split ({len(labels):,} test samples). "
        "They were checked against saved test accuracy values before writing "
        "this file.",
        "",
        "## Accuracy and uncertainty",
        "",
        "Accuracy intervals are 95% Wilson score intervals. Difference "
        "intervals are 95% paired bootstrap intervals for accuracy difference "
        "versus the 128-sample model, stratified by SNR, using 20,000 "
        "resamples. Differences are percentage points. Comparisons are "
        "exploratory and are not adjusted for multiple comparisons.",
        "",
        markdown_table(
            [
                "Strategy",
                "Scope",
                "Accuracy",
                "95% accuracy CI",
                "Difference vs 128 (pp)",
                "95% paired CI (pp)",
                "Interpretation",
            ],
            scope_rows,
        ),
        "",
        "Rows labeled **Too small/unresolved** have paired intervals including "
        "zero, so the observed difference does not support a directional claim "
        "at this precision; this is not evidence that the models are equivalent. "
        "Rows labeled **CI excludes 0; exploratory** are unadjusted and should "
        "not be treated as confirmatory given the many comparisons.",
        "",
        f"Observed differences too small/unresolved by the paired interval "
        f"criterion: {inconclusive_text}",
        "",
        "## Misclassifications by strategy and SNR",
        "",
        "Each entry lists every nonzero off-diagonal true->predicted class count "
        "and its percentage of that true class at the stated SNR. Row support "
        "is 150 per class and SNR in this run.",
        "",
        markdown_table(["Strategy", "SNR", "Confused classes (count; row %)"], confusion_rows),
        "",
        "## Provenance and scope",
        "",
        "Checkpoint selection and the adaptive confidence threshold were "
        "validation-only. The test set is used here solely for final accuracy, "
        "confusion, compute/fallback reporting, and uncertainty estimates. "
        "The generated comparisons do not change the saved models or threshold.",
        "",
        f"Sources: `../evaluate.py`, `../adaptive.py`, `../dataset.py`, "
        f"`../model.py`, `../{run_dir.relative_to(PROJECT_ROOT).as_posix()}/evaluation/test_metrics.json`, "
        "and the four saved checkpoints in the timestamped run.",
        "",
    ]
    (out_dir / "findings.md").write_text("\n".join(content), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    out_dir = PROJECT_ROOT / "report_assets"
    figure_dir = out_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    config = read_json(run_dir / "config.json")
    manifest = read_json(run_dir / "run_manifest.json")
    saved_test = read_json(run_dir / "evaluation" / "test_metrics.json")
    models, checkpoint_config = load_models(run_dir)
    if checkpoint_config != config:
        raise ValueError("Saved run config does not match checkpoint config")

    dataset = build_dataset(
        seed=config["seed"],
        windows_per_pair=config["windows_per_pair"],
        snr_values=tuple(config["snr_values"]),
        window_length=config["window_length"],
    )
    test = dataset["test"]
    labels = test["y"]
    snrs = test["snr_db"]
    threshold = float(saved_test["adaptive_threshold"])
    device = torch.device("cpu")

    predictions = {}
    for length in WINDOW_LENGTHS:
        predictions[str(length)], _ = predict_model(
            models[length], test[f"X_{length}"], device
        )
    adaptive_result = adaptive_predict(
        models[32], models[128], test["X"], threshold, device
    )
    predictions["adaptive"] = adaptive_result["predictions"]

    correctness = {}
    for strategy in STRATEGIES:
        correctness[strategy] = predictions[strategy] == labels
        measured_accuracy = float(np.mean(correctness[strategy]))
        saved_accuracy = saved_test["strategies"][strategy]["accuracy"]
        if not math.isclose(measured_accuracy, saved_accuracy, rel_tol=0, abs_tol=1e-12):
            raise ValueError(
                f"Regenerated {strategy} accuracy does not match saved test metrics"
            )
        for snr in config["snr_values"]:
            mask = snrs == snr
            measured_by_snr = float(np.mean(correctness[strategy][mask]))
            saved_by_snr = saved_test["strategies"][strategy]["accuracy_by_snr"][
                str(snr)
            ]
            if not math.isclose(
                measured_by_snr, saved_by_snr, rel_tol=0, abs_tol=1e-12
            ):
                raise ValueError(
                    f"Regenerated {strategy} accuracy at {snr} dB "
                    "does not match saved test metrics"
                )

    complexity_rows = read_csv(run_dir / "evaluation" / "complexity.csv")
    write_results_tables(out_dir, run_dir, saved_test)

    draw_accuracy_vs_snr(out_dir, correctness, config["snr_values"], snrs)
    draw_accuracy_vs_macs(out_dir, complexity_rows, correctness, labels)
    confusion_snrs = saved_test["confusion_matrix_snrs"]
    draw_confusion_figures(
        out_dir, config["snr_values"], confusion_snrs, snrs, predictions, labels
    )
    write_facts(
        out_dir, run_dir, config, manifest, models, saved_test, threshold
    )
    write_findings(out_dir, run_dir, predictions, labels, snrs)
    print(f"Generated assets from {run_dir.relative_to(PROJECT_ROOT)}")
    for path in sorted(out_dir.rglob("*")):
        if path.is_file():
            print(path.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
