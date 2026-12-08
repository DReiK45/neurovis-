"""Данные: рукописные цифры 8x8 (UCI optdigits, публичное достояние), вшиты в пакет."""
import os
import numpy as np

_DATA = os.path.join(os.path.dirname(__file__), "data", "digits.npz")


def load_digits_data(path=_DATA):
    """Возвращает (X, y): X — float64 (N, 64) в [0, 1], y — int64 (N,)."""
    with np.load(path) as z:
        images = z["images"].astype(np.float64)   # (N, 8, 8) в [0, 16]
        labels = z["labels"].astype(np.int64)
    X = images.reshape(len(images), -1) / 16.0
    return X, labels


def split_data(X, y, test_frac=0.2, seed=42):
    """Перемешивает с фиксированным seed и делит на train/test."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    n_test = int(round(len(X) * test_frac))
    test_idx, train_idx = idx[:n_test], idx[n_test:]
    return X[train_idx], y[train_idx], X[test_idx], y[test_idx]
