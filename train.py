"""Воспроизводимое обучение с L2-регуляризацией. Не требуется при прогнозе."""

import csv
import json
import sys

import numpy as np
from predict import MODEL, features, parse
from scipy.optimize import minimize
from scipy.special import expit


def dataset(path):
    examples, labels = [], []
    with open(path, encoding="utf-8-sig", newline="") as src:
        for i, row in enumerate(csv.DictReader(src), start=2):
            examples.append(features(parse(row, i)))
            labels.append(int(row["is_problem_order"]))
    names = list(examples[0])
    x = np.array([[1.0, *v.values()] for v in examples], dtype=float)
    y = np.array(labels, dtype=float)
    return x, y, names


def _fit(x, y, sample_weight, initial):

    def loss(b):
        z = x @ b
        loss_per_order = np.logaddexp(0, z) - y * z
        value = sample_weight @ loss_per_order + 2.5 * (b @ b)
        gradient = x.T @ ((expit(z) - y) * sample_weight) + 5 * b
        return float(value), gradient

    fit = minimize(
        loss,
        initial,
        method="L-BFGS-B",
        jac=True,
        options={"ftol": 1e-12, "maxiter": 600},
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x


def fit_weights(x, y):
    """Второй проход даёт больше веса пограничным случаям внутри обучающей части."""
    initial = _fit(x, y, np.ones(len(y)), np.zeros(x.shape[1]))
    confidence = expit(1.3 * (x @ initial))
    importance = 4 * confidence * (1 - confidence)
    return _fit(x, y, importance, initial)


def train(path):
    x, y, names = dataset(path)
    weights = fit_weights(x, y)
    model = {
        "intercept": float(weights[0]),
        "weights": dict(zip(names, weights[1:].tolist())),
    }
    MODEL.write_text(json.dumps(model, indent=2), encoding="utf-8")


if __name__ == "__main__":
    train(sys.argv[1])
