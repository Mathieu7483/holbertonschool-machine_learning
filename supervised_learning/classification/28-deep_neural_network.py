#!/usr/bin/env python3
"""Module defining DeepNeuralNetwork with configurable hidden activations."""

import os
import pickle
import matplotlib.pyplot as plt
import numpy as np


class DeepNeuralNetwork:
    """Defines a deep neural network performing multiclass classification."""

    def __init__(self, nx, layers, activation='sig'):
        """Initialize the deep neural network."""
        if not isinstance(nx, int) or isinstance(nx, bool):
            raise TypeError("nx must be an integer")
        if nx < 1:
            raise ValueError("nx must be a positive integer")
        if not isinstance(layers, list) or len(layers) == 0:
            raise TypeError("layers must be a list of positive integers")

        self.__L = len(layers)
        self.__cache = {}
        self.__weights = {}

        for i in range(self.__L):
            nodes = layers[i]
            if (not isinstance(nodes, int) or isinstance(nodes, bool)
                    or nodes < 1):
                raise TypeError("layers must be a list of positive integers")

            prev_nodes = nx if i == 0 else layers[i - 1]
            key_w = "W{}".format(i + 1)
            key_b = "b{}".format(i + 1)

            self.__weights[key_w] = (
                np.random.randn(nodes, prev_nodes) * np.sqrt(2 / prev_nodes)
            )
            self.__weights[key_b] = np.zeros((nodes, 1))

        if activation not in ('sig', 'tanh'):
            raise ValueError("activation must be 'sig' or 'tanh'")
        self.__activation = activation

    @property
    def L(self):
        """Get the number of layers in the neural network."""
        return self.__L

    @property
    def cache(self):
        """Get the dictionary holding intermediary values."""
        return self.__cache

    @property
    def weights(self):
        """Get the dictionary holding weights and biases."""
        return self.__weights

    @property
    def activation(self):
        """Get the activation function used in hidden layers."""
        return self.__activation

    def forward_prop(self, X):
        """Calculate the forward propagation of the neural network."""
        self.__cache["A0"] = X

        for i in range(self.__L):
            w = self.__weights["W{}".format(i + 1)]
            b = self.__weights["b{}".format(i + 1)]
            a_prev = self.__cache["A{}".format(i)]
            z = np.matmul(w, a_prev) + b

            if i < self.__L - 1:
                if self.__activation == 'sig':
                    self.__cache["A{}".format(i + 1)] = 1 / (1 + np.exp(-z))
                else:
                    self.__cache["A{}".format(i + 1)] = np.tanh(z)
            else:
                z_shifted = z - np.max(z, axis=0, keepdims=True)
                exp_z = np.exp(z_shifted)
                self.__cache["A{}".format(i + 1)] = exp_z / np.sum(
                    exp_z, axis=0, keepdims=True
                )

        last_key = "A{}".format(self.__L)
        return self.__cache[last_key], self.__cache

    def cost(self, Y, A):
        """Calculate the cost of the model using multiclass cross-entropy."""
        m = Y.shape[1]
        cost = -(1 / m) * np.sum(Y * np.log(A))
        return cost

    def evaluate(self, X, Y):
        """Evaluate the neural network's predictions."""
        A, _ = self.forward_prop(X)
        cost = self.cost(Y, A)
        max_a = np.max(A, axis=0, keepdims=True)
        prediction = np.where(A == max_a, 1, 0)
        return prediction, cost

    def gradient_descent(self, Y, cache, alpha=0.05):
        """Calculate one pass of gradient descent on the neural network."""
        m = Y.shape[1]
        dz = cache["A{}".format(self.__L)] - Y

        for i in range(self.__L, 0, -1):
            a_prev = cache["A{}".format(i - 1)]
            w_key = "W{}".format(i)
            b_key = "b{}".format(i)
            w = self.__weights[w_key]
            b = self.__weights[b_key]

            dw = (1 / m) * np.matmul(dz, a_prev.T)
            db = (1 / m) * np.sum(dz, axis=1, keepdims=True)

            if i > 1:
                if self.__activation == 'sig':
                    g_prime = a_prev * (1 - a_prev)
                else:
                    g_prime = 1 - (a_prev ** 2)
                dz = np.matmul(w.T, dz) * g_prime

            self.__weights[w_key] = w - alpha * dw
            self.__weights[b_key] = b - alpha * db

    def train(self, X, Y, iterations=5000, alpha=0.05, verbose=True,
              graph=True, step=100):
        """Train the deep neural network."""
        if not isinstance(iterations, int) or isinstance(iterations, bool):
            raise TypeError("iterations must be an integer")
        if iterations <= 0:
            raise ValueError("iterations must be a positive integer")
        if not isinstance(alpha, float):
            raise TypeError("alpha must be a float")
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        if verbose or graph:
            if not isinstance(step, int) or isinstance(step, bool):
                raise TypeError("step must be an integer")
            if step <= 0 or step > iterations:
                raise ValueError("step must be positive and <= iterations")

        x_points = []
        y_points = []

        for i in range(iterations + 1):
            if i == 0:
                A, cache = self.forward_prop(X)
            else:
                self.gradient_descent(Y, cache, alpha)
                A, cache = self.forward_prop(X)

            if i % step == 0 or i == iterations:
                c = self.cost(Y, A)
                if verbose:
                    print("Cost after {} iterations: {}".format(i, c))
                if graph:
                    x_points.append(i)
                    y_points.append(c)

        if graph:
            plt.plot(x_points, y_points, "b")
            plt.xlabel("iteration")
            plt.ylabel("cost")
            plt.title("Training Cost")
            plt.show()

        return self.evaluate(X, Y)

    def save(self, filename):
        """Save the instance object to a file in pickle format."""
        if not filename.endswith(".pkl"):
            filename = "{}.pkl".format(filename)
        with open(filename, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(filename):
        """Load a pickled DeepNeuralNetwork object."""
        if not os.path.exists(filename):
            return None
        with open(filename, "rb") as f:
            return pickle.load(f)
