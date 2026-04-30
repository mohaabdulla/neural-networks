"""Exercise 5: adapt the output layer for regression."""

from __future__ import annotations

import math

import numpy as np


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def mean_squared_error_custom(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean((y_true - y_pred) ** 2))


class Neuron:
    def __init__(self, weight1: float, weight2: float, bias: float, regression: bool):
        self.weights_1 = weight1
        self.weights_2 = weight2
        self.bias = bias
        self.regression = regression

    def feedforward(self, x1: float, x2: float) -> float:
        total = (x1 * self.weights_1) + (x2 * self.weights_2) + self.bias
        if self.regression:
            return total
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
    neuron_h1 = Neuron(0.05, 0.001, 0, False)
    neuron_h2 = Neuron(0.002, 0.003, 0, False)
    neuron_o1 = Neuron(2, 7, 10, True)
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
    targets = np.array([16, 10, 19, 16], dtype=float)

    predictions = np.array([network.feedforward(x1, x2) for x1, x2 in inputs])
    mse = mean_squared_error_custom(targets, predictions)
    return predictions, mse


if __name__ == "__main__":
    neuron = Neuron(0, 1, 4, True)
    print(f"single neuron regression output: {neuron.feedforward(2, 3)}")

    predictions, mse = student_predictions()
    print("predictions:", predictions)
    print("mse:", mse)
