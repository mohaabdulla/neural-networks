"""Exercise 3: implement log loss."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import log_loss


def log_loss_custom(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute binary log loss with clipping for numerical stability."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)
    loss = -np.mean((y_true * np.log(y_pred)) + ((1 - y_true) * np.log(1 - y_pred)))
    return float(loss)


if __name__ == "__main__":
    y_true = np.array([0, 1, 1, 0, 1])
    y_pred = np.array([0.1, 0.8, 0.6, 0.5, 0.3])

    custom_loss = log_loss_custom(y_true, y_pred)
    sklearn_loss = log_loss(y_true, y_pred)

    print(f"custom log loss: {custom_loss}")
    print(f"sklearn log loss: {sklearn_loss}")
