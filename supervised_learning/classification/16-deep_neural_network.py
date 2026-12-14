#!/usr/bin/env python3
"""Module defining DeepNeuralNetwork for binary classification."""

import numpy as np


class DeepNeuralNetwork:
    """Defines a deep neural network performing binary classification."""

    def __init__(self, nx, layers):
        """Initialize the deep neural network."""
        if not isinstance(nx, int) or isinstance(nx, bool):
            raise TypeError("nx must be an integer")
        if nx < 1:
            raise ValueError("nx must be a positive integer")
        if not isinstance(layers, list) or len(layers) == 0:
            raise TypeError("layers must be a list of positive integers")

        self.L = len(layers)
        self.cache = {}
        self.weights = {}

        for i in range(self.L):
            nodes = layers[i]
            if (
                not isinstance(nodes, int)
                or isinstance(nodes, bool)
                or nodes < 1
            ):
                raise TypeError("layers must be a list of positive integers")

            prev_nodes = nx if i == 0 else layers[i - 1]
            key_w = "W{}".format(i + 1)
            key_b = "b{}".format(i + 1)

            self.weights[key_w] = (
                np.random.randn(nodes, prev_nodes) * np.sqrt(2 / prev_nodes)
            )
            self.weights[key_b] = np.zeros((nodes, 1))
