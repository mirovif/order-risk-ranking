"""Оценка на отложенных частях без перезаписи модели."""

import sys

import numpy as np
from scipy.special import expit
from train import dataset, fit_weights


def evaluate(path):
    x, y, _ = dataset(path)
    scores = np.zeros(len(y))
    for seed in (982, 983, 984):
        rng = np.random.default_rng(seed)
        groups = np.zeros(len(y), dtype=int)
        for label in (0, 1):
            ids = rng.permutation(np.flatnonzero(y == label))
            groups[ids] = np.arange(len(ids)) % 5
        for fold in range(5):
            test = groups == fold
            weights = fit_weights(x[~test], y[~test])
            scores[test] += expit(x[test] @ weights) / 3
    k = max(1, len(y) // 5)
    top = np.argsort(-scores, kind="stable")[:k]
    print(f"Precision@20% = {y[top].mean():.4f} ({int(y[top].sum())}/{k})")
    print(f"Доля проблемных заказов = {y.mean():.4f}")


if __name__ == "__main__":
    evaluate(sys.argv[1])
