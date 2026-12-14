"""Run four fixed-window models, adaptive evaluation, and artifact verification."""

import argparse
import contextlib
from datetime import datetime, timezone
import hashlib
import json
import matplotlib
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import tempfile

import numpy as np
import torch

from dataset import SNR_VALUES, WINDOW_LENGTHS, build_dataset
from evaluate import evaluate_checkpoint_dir
from train import train_models


PROJECT_DIR = Path(__file__).resolve().parent
SOURCE_FILES = (
    "adaptive.py",
    "dataset.py",
    "evaluate.py",
    "model.py",
    "run_experiment.py",
    "signals.py",
    "train.py",
    "requirements.txt",
    "tests/test_adaptive.py",
    "tests/test_project_pipeline.py",
)


class _Tee:
    """Write progress to both the terminal and a persistent log."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def _write_json(path: Path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _hash_files(directory: Path):
    return {
        path.relative_to(directory).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(directory.iterdir())
        if path.is_file()
    }


def run_pipeline(
    output_dir: Path,
    *,
    seed: int = 2026,
    epochs: int = 10,
    windows_per_pair: int = 1000,
    batch_size: int = 64,
    learning_rate: float = 0.001,
    snr_values=SNR_VALUES,
    command: str | None = None,
):
    """Train and evaluate into a new directory without replacing prior results."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    if epochs <= 0 or batch_size <= 0 or learning_rate <= 0:
        raise ValueError("epochs, batch_size, and learning_rate must be positive")
    if windows_per_pair < 7:
        raise ValueError("windows_per_pair must be at least 7")
    snr_values = tuple(int(value) for value in snr_values)
    config = {
        "seed": int(seed),
        "epochs": int(epochs),
        "windows_per_pair": int(windows_per_pair),
        "snr_values": list(snr_values),
        "window_length": 128,
        "window_lengths": list(WINDOW_LENGTHS),
        "batch_size": int(batch_size),
        "learning_rate": float(learning_rate),
        "input": "raw I/Q",
        "architecture": "ModulationCNN",
        "optimizer": "Adam",
        "loss": "CrossEntropyLoss",
        "device": "cpu",
        "adaptive_method": "32-sample confidence threshold with 128-sample fallback",
    }
    _write_json(output_dir / "config.json", config)
    commit_hash = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=PROJECT_DIR,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    git_status = subprocess.run(
        ["git", "status", "--short"],
        cwd=PROJECT_DIR,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    source_hashes = {
        name: hashlib.sha256((PROJECT_DIR / name).read_bytes()).hexdigest()
        for name in SOURCE_FILES
    }

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)
    dataset = build_dataset(
        seed=seed, windows_per_pair=windows_per_pair, snr_values=snr_values
    )
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir()
    with (output_dir / "training.log").open("w", encoding="utf-8") as log:
        with contextlib.redirect_stdout(_Tee(sys.stdout, log)):
            train_models(
                dataset,
                checkpoint_dir,
                config,
                torch.device("cpu"),
            )

    evaluation_dir = output_dir / "evaluation"
    with (output_dir / "evaluation.log").open("w", encoding="utf-8") as log:
        with contextlib.redirect_stdout(_Tee(sys.stdout, log)):
            result = evaluate_checkpoint_dir(checkpoint_dir, evaluation_dir)
            print(
                "Held-out test accuracy:",
                {
                    strategy: metrics["accuracy"]
                    for strategy, metrics in result["strategies"].items()
                },
            )

    with tempfile.TemporaryDirectory(
        prefix=".evaluation-recheck-", dir=output_dir
    ) as temporary_dir:
        recheck_dir = Path(temporary_dir) / "evaluation"
        rechecked = evaluate_checkpoint_dir(checkpoint_dir, recheck_dir)
        original_hashes = _hash_files(evaluation_dir)
        recheck_hashes = _hash_files(recheck_dir)
    if original_hashes != recheck_hashes or result != rechecked:
        raise RuntimeError("Checkpoint-based evaluation did not reproduce the saved outputs")

    checkpoint_paths = [
        f"checkpoints/model_{length}_best.pt" for length in WINDOW_LENGTHS
    ]
    _write_json(
        output_dir / "evaluation_reproducibility.json",
        {
            "checkpoint_evaluation_reproduced": True,
            "compared_artifacts": sorted(original_hashes),
            "sha256": original_hashes,
        },
    )
    _write_json(
        output_dir / "run_manifest.json",
        {
            "commit_hash": commit_hash,
            "git_worktree_status_at_run": git_status,
            "source_files_sha256": source_hashes,
            "command": command or shlex.join([sys.executable, *sys.argv]),
            "runtime_environment": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "torch": torch.__version__,
                "matplotlib": matplotlib.__version__,
            },
            "seed": seed,
            "config": config,
            "checkpoints": checkpoint_paths,
            "training_log": "training.log",
            "evaluation_log": "evaluation.log",
            "evaluation_reproducibility": "evaluation_reproducibility.json",
            "evaluation_outputs": sorted(original_hashes),
        },
    )
    return output_dir


def _new_output_dir(results_root: Path):
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    output_dir = results_root / f"run_{timestamp}"
    results_root.mkdir(parents=True, exist_ok=True)
    return output_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--windows-per-pair", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--snr-values", type=int, nargs="+", default=SNR_VALUES)
    args = parser.parse_args()
    output_dir = _new_output_dir(args.results_root)
    run_pipeline(
        output_dir,
        seed=args.seed,
        epochs=args.epochs,
        windows_per_pair=args.windows_per_pair,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        snr_values=args.snr_values,
        command=shlex.join([sys.executable, *sys.argv]),
    )
    print(f"Results: {output_dir}")


if __name__ == "__main__":
    main()
