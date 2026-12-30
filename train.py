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


def fit_weights(x, y):

    def loss(b):
        z = x @ b
        return float((np.logaddexp(0, z) - y * z).sum() + 2.5 * (b @ b)), x.T @ (
            expit(z) - y
        ) + 5 * b

    fit = minimize(
        loss,
        np.zeros(x.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options={"ftol": 1e-12, "maxiter": 600},
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x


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
