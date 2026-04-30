"""Exercise 2: combine neurons into a tiny neural network."""

from __future__ import annotations

import math


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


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
        y = self.o1.feedforward(out_h1, out_h2)
        return y


if __name__ == "__main__":
    neuron_h1 = Neuron(1, 2, -1)
    neuron_h2 = Neuron(0.5, 1, 0)
    neuron_o1 = Neuron(2, 0, 1)
    network = OurNeuralNetwork(neuron_h1, neuron_h2, neuron_o1)
    print(network.feedforward(2, 3))
