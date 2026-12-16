"""Matplotlib visualizations for truth tables, loss and decision regions."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


def plot_loss(losses):
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(losses, linewidth=1.8)
    ax.set(title="Training loss", xlabel="Epoch", ylabel="Binary cross-entropy")
    ax.grid(alpha=.25)
    fig.tight_layout()
    return fig


def plot_decision_boundary(model, X, y, title="Decision boundary"):
    grid = np.linspace(-0.5, 1.5, 180)
    xx, yy = np.meshgrid(grid, grid)
    points = np.c_[xx.ravel(), yy.ravel()]
    probabilities = model.predict_proba(points).reshape(xx.shape)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.contourf(xx, yy, probabilities, levels=np.linspace(0, 1, 11), cmap="RdYlBu", alpha=.48)
    ax.contour(xx, yy, probabilities, levels=[.5], colors="black", linewidths=1.5)
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap="bwr", edgecolors="black", s=110, zorder=3)
    for (a, b), target in zip(X, y):
        ax.annotate(f"{int(target)}", (a, b), xytext=(6, 7), textcoords="offset points")
    ax.set(xlim=(-.5, 1.5), ylim=(-.5, 1.5), xlabel="Input A", ylabel="Input B", title=title)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); ax.grid(alpha=.2)
    fig.tight_layout()
    return fig
