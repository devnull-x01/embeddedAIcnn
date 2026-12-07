"""Demonstrate one reproducible short-then-long modulation classification."""

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from adaptive import estimate_macs
from dataset import MODULATION_LABELS, generate_window
from evaluate import load_full_models
from model import ModulationCNN


PROJECT_DIR = Path(__file__).resolve().parent
SHORT_CHECKPOINT = PROJECT_DIR / "checkpoints_full_seed2026" / "X_short_best.pt"
LONG_CHECKPOINT = PROJECT_DIR / "checkpoints_full_seed2026" / "X_best.pt"
THRESHOLD_FILE = PROJECT_DIR / "adaptive_results_seed2026" / "threshold_decision.json"
CLASS_NAMES = tuple(MODULATION_LABELS)


@dataclass(frozen=True)
class DemoResult:
    """Results for one simulated signal and its adaptive inference path."""

    modulation: str
    snr_db: float
    seed: int
    probabilities: dict[str, float]
    short_prediction: str
    confidence: float
    threshold: float
    fallback: bool
    long_prediction: str | None
    final_prediction: str
    estimated_macs: int


def load_models() -> tuple[ModulationCNN, ModulationCNN]:
    """Load and validate the existing full CPU checkpoints."""
    missing = [path for path in (SHORT_CHECKPOINT, LONG_CHECKPOINT) if not path.is_file()]
    if missing:
        paths = ", ".join(str(path) for path in missing)
        raise FileNotFoundError(f"Required model checkpoint(s) not found: {paths}")

    try:
        short_model, long_model, _ = load_full_models(
            SHORT_CHECKPOINT, LONG_CHECKPOINT
        )
    except KeyError as error:
        raise ValueError(
            "Invalid checkpoint structure; expected the full short and long "
            f"checkpoint fields in {SHORT_CHECKPOINT} and {LONG_CHECKPOINT}: {error}"
        ) from error
    except RuntimeError as error:
        raise ValueError(
            "Incompatible model weights in the full short or long checkpoint "
            f"({SHORT_CHECKPOINT}, {LONG_CHECKPOINT}): {error}"
        ) from error
    short_model.eval()
    long_model.eval()
    return short_model, long_model


def load_threshold() -> float:
    """Read the fixed validation-selected threshold from the saved decision."""
    if not THRESHOLD_FILE.is_file():
        raise FileNotFoundError(
            f"Validation threshold file not found: {THRESHOLD_FILE}"
        )
    try:
        decision = json.loads(THRESHOLD_FILE.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid JSON in validation threshold file {THRESHOLD_FILE}: {error}"
        ) from error

    try:
        threshold = decision["selected"]["threshold"]
    except (KeyError, TypeError) as error:
        raise ValueError(
            f"Validation threshold file has no selected threshold: {THRESHOLD_FILE}"
        ) from error

    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError("The selected confidence threshold must be numeric")
    threshold = float(threshold)
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("The selected confidence threshold must be between 0 and 1")
    return threshold


def run_demo(
    modulation: str,
    snr_db: float,
    seed: int,
    short_model: torch.nn.Module,
    long_model: torch.nn.Module,
    threshold: float,
) -> DemoResult:
    """Generate one signal and run the actual short-then-long model path."""
    if modulation not in MODULATION_LABELS:
        raise ValueError(f"Unsupported modulation: {modulation!r}")
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("The confidence threshold must be between 0 and 1")

    window = generate_window(
        modulation, snr_db, window_length=128, rng=np.random.default_rng(seed)
    )
    short_input = torch.from_numpy(window[:32][None, :, :].astype(np.float32))

    short_model.eval()
    long_model.eval()
    with torch.inference_mode():
        probabilities_tensor = torch.softmax(short_model(short_input), dim=1)[0]
        probabilities_array = probabilities_tensor.cpu().numpy()
        probabilities = {
            name: float(probabilities_array[index])
            for index, name in enumerate(CLASS_NAMES)
        }
        short_index = int(probabilities_tensor.argmax().item())
        short_prediction = CLASS_NAMES[short_index]
        confidence = float(probabilities_tensor.max().item())
        fallback = confidence < threshold

        long_prediction = None
        if fallback:
            long_input = torch.from_numpy(window[None, :, :].astype(np.float32))
            long_index = int(long_model(long_input).argmax(dim=1).item())
            long_prediction = CLASS_NAMES[long_index]

    final_prediction = long_prediction if fallback else short_prediction
    estimated_macs = estimate_macs(32)
    if fallback:
        estimated_macs += estimate_macs(128)

    return DemoResult(
        modulation=modulation,
        snr_db=float(snr_db),
        seed=seed,
        probabilities=probabilities,
        short_prediction=short_prediction,
        confidence=confidence,
        threshold=float(threshold),
        fallback=fallback,
        long_prediction=long_prediction,
        final_prediction=final_prediction,
        estimated_macs=estimated_macs,
    )


def format_result(result: DemoResult) -> str:
    """Format the simulation ground truth and model outputs for a presentation."""
    fallback_text = (
        "YES (confidence < threshold)"
        if result.fallback
        else "NO (confidence >= threshold)"
    )
    lines = [
        "Adaptive modulation inference demo",
        "This is one synthetic inference example, not an aggregate accuracy measurement.",
        f"Random seed: {result.seed}",
        f"Requested SNR (simulation input): {result.snr_db:g} dB",
        f"True modulation (simulation only): {result.modulation}",
        "",
        "Short-model class probabilities:",
    ]
    lines.extend(
        f"  {class_name:6s} {result.probabilities[class_name]:.6f}"
        for class_name in CLASS_NAMES
    )
    lines.extend(
        [
            f"Short-model prediction: {result.short_prediction}",
            f"Maximum softmax confidence: {result.confidence:.6f}",
            f"Fallback threshold: {result.threshold:.10f}",
            f"Fallback occurred: {fallback_text}",
            (
                f"Long-model prediction: {result.long_prediction}"
                if result.long_prediction is not None
                else "Long-model prediction: not run"
            ),
            f"Final prediction: {result.final_prediction}",
            f"Estimated MACs for this inference path: {result.estimated_macs:,}",
            "MACs are estimated operations, not measured hardware latency or energy.",
            "The simulated true modulation is for evaluation only; a real receiver does not know it.",
        ]
    )
    return "\n".join(lines)


def _finite_float(value: str) -> float:
    """Parse a finite floating-point command-line argument."""
    try:
        number = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a number") from error
    if not math.isfinite(number):
        raise argparse.ArgumentTypeError("must be finite")
    return number


def _build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser for the simulation demo."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--modulation",
        choices=CLASS_NAMES,
        required=True,
        help="simulated ground-truth modulation",
    )
    parser.add_argument("--snr", type=_finite_float, required=True, help="SNR in dB")
    parser.add_argument("--seed", type=int, default=2026, help="signal RNG seed")
    return parser


def main() -> None:
    """Run the demo on CPU and print the inference decisions."""
    parser = _build_parser()
    args = parser.parse_args()

    try:
        short_model, long_model = load_models()
        threshold = load_threshold()
        result = run_demo(
            args.modulation,
            args.snr,
            args.seed,
            short_model,
            long_model,
            threshold,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(format_result(result))


if __name__ == "__main__":
    main()
