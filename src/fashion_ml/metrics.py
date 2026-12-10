from __future__ import annotations

import numpy as np


def wape(y, yhat) -> float:
    """Weighted absolute percentage error: sum|e| / sum(y). Robust to zero-sales weeks."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(np.abs(y - yhat).sum() / max(y.sum(), 1e-9))


def bias(y, yhat) -> float:
    """Positive = over-forecasting (excess stock); negative = under-forecasting (lost sales)."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float((yhat - y).sum() / max(y.sum(), 1e-9))


def mae(y, yhat) -> float:
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(yhat, float))))


def apk(actual: list, predicted: list, k: int = 12) -> float:
    """Average precision at k (the H&M Kaggle competition metric is MAP@12)."""
    if not actual:
        return 0.0
    predicted = predicted[:k]
    score, hits, seen = 0.0, 0, set()
    for i, p in enumerate(predicted):
        if p in actual and p not in seen:
            hits += 1
            score += hits / (i + 1.0)
        seen.add(p)
    return score / min(len(actual), k)


def mapk(actuals: list[list], predictions: list[list], k: int = 12) -> float:
    return float(np.mean([apk(a, p, k) for a, p in zip(actuals, predictions)]))
