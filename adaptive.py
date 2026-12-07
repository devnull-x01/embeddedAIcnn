"""Adaptive short-then-long inference and MAC estimates."""

import numpy as np
import torch


def estimate_macs(sample_count: int) -> int:
    """Estimate weight multiply-accumulate operations for one model input."""
    first_conv = sample_count * 16 * 2 * 5
    second_conv = sample_count * 32 * 16 * 3
    linear = 32 * 3
    return first_conv + second_conv + linear


def predict_model(model, windows: np.ndarray, device: torch.device, batch_size: int = 256):
    """Return predictions and maximum softmax confidence for windows."""
    model.eval()
    predictions = []
    confidences = []
    with torch.no_grad():
        for start in range(0, len(windows), batch_size):
            batch = torch.from_numpy(windows[start : start + batch_size].astype(np.float32))
            probabilities = torch.softmax(model(batch.to(device)), dim=1)
            confidence, prediction = probabilities.max(dim=1)
            predictions.append(prediction.cpu().numpy())
            confidences.append(confidence.cpu().numpy())
    return np.concatenate(predictions), np.concatenate(confidences)


def adaptive_predict(
    short_model,
    long_model,
    windows: np.ndarray,
    threshold: float,
    device: torch.device,
    batch_size: int = 256,
):
    """Run short inference and send only uncertain rows through the long model."""
    short_windows = windows[:, :32, :]
    short_predictions, confidence = predict_model(
        short_model, short_windows, device, batch_size
    )
    fallback = confidence < threshold
    predictions = short_predictions.copy()
    long_predictions = np.full(len(windows), -1, dtype=int)
    if np.any(fallback):
        long_predictions[fallback], _ = predict_model(
            long_model, windows[fallback], device, batch_size
        )
        predictions[fallback] = long_predictions[fallback]
    return {
        "predictions": predictions,
        "short_predictions": short_predictions,
        "long_predictions": long_predictions,
        "confidence": confidence,
        "fallback": fallback,
    }
