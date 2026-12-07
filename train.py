"""Train short- and long-window modulation classifiers."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from dataset import SNR_VALUES, build_dataset
from model import ModulationCNN


DEFAULT_CHECKPOINT_DIR = Path("checkpoints")


def _loader(split, input_key: str, batch_size: int, shuffle: bool) -> DataLoader:
    """Convert a dataset split into a PyTorch data loader."""
    inputs = torch.from_numpy(split[input_key].astype(np.float32))
    labels = torch.from_numpy(split["y"].astype(np.int64))
    return DataLoader(TensorDataset(inputs, labels), batch_size=batch_size, shuffle=shuffle)


def _validation_accuracy(model, loader, device: torch.device) -> float:
    """Calculate accuracy without updating model weights."""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in loader:
            logits = model(inputs.to(device))
            correct += (logits.argmax(dim=1) == labels.to(device)).sum().item()
            total += labels.numel()
    return correct / total


def _accuracy_by_snr(model, split, input_key: str, device: torch.device) -> dict:
    """Calculate selected-checkpoint validation accuracy for each SNR."""
    model.eval()
    results = {}
    with torch.no_grad():
        for snr_db in np.unique(split["snr_db"]):
            mask = split["snr_db"] == snr_db
            inputs = torch.from_numpy(split[input_key][mask].astype(np.float32))
            labels = torch.from_numpy(split["y"][mask].astype(np.int64))
            predictions = model(inputs.to(device)).argmax(dim=1).cpu()
            results[int(snr_db)] = float((predictions == labels).float().mean())
    return results


def train_model(
    train_split,
    validation_split,
    input_key: str,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    device: torch.device,
    checkpoint_path: Path,
    config: dict,
) -> tuple[ModulationCNN, float]:
    """Train one model and save its best validation checkpoint."""
    model = ModulationCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_function = nn.CrossEntropyLoss()
    train_loader = _loader(train_split, input_key, batch_size, shuffle=True)
    validation_loader = _loader(
        validation_split, input_key, batch_size, shuffle=False
    )
    best_accuracy = -1.0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_items = 0
        for inputs, labels in train_loader:
            optimizer.zero_grad()
            logits = model(inputs.to(device))
            loss = loss_function(logits, labels.to(device))
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)
            total_items += labels.size(0)

        validation_accuracy = _validation_accuracy(model, validation_loader, device)
        average_loss = total_loss / total_items
        print(
            f"{input_key}: epoch {epoch}/{epochs}, "
            f"loss={average_loss:.4f}, validation_accuracy={validation_accuracy:.4f}"
        )
        if validation_accuracy > best_accuracy:
            best_accuracy = validation_accuracy
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": config,
                    "input_key": input_key,
                    "epoch": epoch,
                    "best_validation_accuracy": best_accuracy,
                },
                checkpoint_path,
            )

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model, best_accuracy


def parse_args() -> argparse.Namespace:
    """Parse training configuration from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--windows-per-pair", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    return parser.parse_args()


def main() -> None:
    """Build one dataset and train both classifiers."""
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cpu")
    dataset = build_dataset(seed=args.seed, windows_per_pair=args.windows_per_pair)
    config = {
        "seed": args.seed,
        "epochs": args.epochs,
        "windows_per_pair": args.windows_per_pair,
        "snr_values": list(SNR_VALUES),
        "window_length": 128,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
    }
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for input_key in ("X_short", "X"):
        checkpoint_path = args.checkpoint_dir / f"{input_key}_best.pt"
        model, best_accuracy = train_model(
            dataset["train"],
            dataset["validation"],
            input_key,
            args.epochs,
            args.batch_size,
            args.learning_rate,
            device,
            checkpoint_path,
            config,
        )
        by_snr = _accuracy_by_snr(model, dataset["validation"], input_key, device)
        print(f"{input_key}: best validation accuracy={best_accuracy:.4f}")
        print(f"{input_key}: validation accuracy by SNR={by_snr}")
        print(f"{input_key}: checkpoint={checkpoint_path}")


if __name__ == "__main__":
    main()
