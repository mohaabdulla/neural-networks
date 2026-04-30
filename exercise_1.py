"""Exercise 1: implement a single neuron."""

from __future__ import annotations

import math


def sigmoid(x: float) -> float:
    """Return the sigmoid activation of x."""
    return 1 / (1 + math.exp(-x))


class Neuron:
    def __init__(self, weight1: float, weight2: float, bias: float):
        self.weights_1 = weight1
        self.weights_2 = weight2
        self.bias = bias

    def feedforward(self, x1: float, x2: float) -> float:
        total = (x1 * self.weights_1) + (x2 * self.weights_2) + self.bias
        y = sigmoid(total)
        return y


if __name__ == "__main__":
    neuron = Neuron(0, 1, 4)
    print(neuron.feedforward(2, 3))
