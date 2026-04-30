"""Exercise 4: forward propagation and log loss on a tiny dataset."""

from __future__ import annotations

import math

import numpy as np


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def log_loss_custom(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)
    loss = -np.mean((y_true * np.log(y_pred)) + ((1 - y_true) * np.log(1 - y_pred)))
    return float(loss)


class Neuron:
    def __init__(self, weight1: float, weight2: float, bias: float):
        self.weights_1 = weight1
        self.weights_2 = weight2
        self.bias = bias

    def feedforward(self, x1: float, x2: float) -> float:
        total = (x1 * self.weights_1) + (x2 * self.weights_2) + self.bias
        return sigmoid(total)


class OurNeuralNetwork:
    def __init__(self, neuron_h1: Neuron, neuron_h2: Neuron, neuron_o1: Neuron):
        self.h1 = neuron_h1
        self.h2 = neuron_h2
        self.o1 = neuron_o1

    def feedforward(self, x1: float, x2: float) -> float:
        out_h1 = self.h1.feedforward(x1, x2)
        out_h2 = self.h2.feedforward(x1, x2)
        return self.o1.feedforward(out_h1, out_h2)


def student_predictions() -> tuple[np.ndarray, float]:
    neuron_h1 = Neuron(0.05, 0.001, 0)
    neuron_h2 = Neuron(0.02, 0.003, 0)
    neuron_o1 = Neuron(2, 0, 0)
    network = OurNeuralNetwork(neuron_h1, neuron_h2, neuron_o1)

    inputs = np.array(
        [
            [12, 15],  # Bob
            [10, 9],   # Eli
            [18, 18],  # Tom
            [13, 14],  # Ryan
        ],
        dtype=float,
    )
    targets = np.array([1, 0, 1, 1], dtype=float)

    predictions = np.array([network.feedforward(x1, x2) for x1, x2 in inputs])
    loss = log_loss_custom(targets, predictions)
    return predictions, loss


if __name__ == "__main__":
    predictions, loss = student_predictions()
    print("predictions:", predictions)
    print("log loss:", loss)
