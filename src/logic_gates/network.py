"""Small NumPy MLP used to demonstrate learning Boolean functions."""
from __future__ import annotations

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, - the_clip, the_clip)
    return 1.0 / (1.0 + np.exp(-z))


the_clip = 50.0


class MLP:
    def __init__(self, input_size: int, hidden_size: int = 4, seed: int = 7):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, 0.8, (input_size, hidden_size))
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = rng.normal(0, 0.8, (hidden_size, 1))
        self.b2 = np.zeros((1, 1))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        hidden = np.tanh(X @ self.W1 + self.b1)
        return sigmoid(hidden @ self.W2 + self.b2)

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 5000,
            learning_rate: float = 0.08) -> list[float]:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1, 1)
        losses: list[float] = []
        n = len(X)
        for _ in range(epochs):
            z1 = X @ self.W1 + self.b1
            a1 = np.tanh(z1)
            a2 = sigmoid(a1 @ self.W2 + self.b2)
            eps = 1e-8
            loss = -np.mean(y * np.log(a2 + eps) + (1-y) * np.log(1-a2 + eps))
            losses.append(float(loss))
            dz2 = (a2 - y) / n
            dW2 = a1.T @ dz2
            db2 = np.sum(dz2, axis=0, keepdims=True)
            dz1 = (dz2 @ self.W2.T) * (1 - a1 ** 2)
            dW1 = X.T @ dz1
            db1 = np.sum(dz1, axis=0, keepdims=True)
            self.W2 -= learning_rate * dW2
            self.b2 -= learning_rate * db2
            self.W1 -= learning_rate * dW1
            self.b1 -= learning_rate * db1
        return losses


def train_gate(gate_name: str, hidden_size: int = 4, epochs: int = 5000,
               learning_rate: float = 0.08, seed: int = 7):
    from .gates import get_gate
    gate = get_gate(gate_name)
    if gate.arity != 2:
        raise ValueError("The MLP demo currently supports two-input gates only.")
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y = np.array([gate.evaluate(*row) for row in X], dtype=float)
    model = MLP(2, hidden_size=hidden_size, seed=seed)
    losses = model.fit(X, y, epochs=epochs, learning_rate=learning_rate)
    return model, X, y, losses
