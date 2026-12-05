"""A small PCA implementation based on NumPy's singular value decomposition."""

import numpy as np


class PCA:
    """Principal component analysis with train-only centering.

    Parameters
    ----------
    n_components : int
        Number of principal directions to retain.
    """

    def __init__(self, n_components):
        if not isinstance(n_components, (int, np.integer)) or n_components < 1:
            raise ValueError("n_components must be a positive integer")
        self.n_components = int(n_components)

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError("X must be a two-dimensional array")
        n_samples, n_features = X.shape
        if not n_samples or not n_features:
            raise ValueError("X must contain at least one sample and feature")
        if self.n_components > min(n_samples, n_features):
            raise ValueError(
                "n_components cannot exceed min(n_samples, n_features) "
                f"({min(n_samples, n_features)})"
            )
        self.mean_ = X.mean(axis=0)
        centered = X - self.mean_
        _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
        self.components_ = vt[: self.n_components].copy()
        self.singular_values_ = singular_values[: self.n_components].copy()
        variance = singular_values**2 / (n_samples - 1 if n_samples > 1 else 1)
        total_variance = variance.sum()
        self.explained_variance_ = variance[: self.n_components]
        self.explained_variance_ratio_ = (
            self.explained_variance_ / total_variance
            if total_variance > 0
            else np.zeros(self.n_components, dtype=np.float64)
        )
        self.n_features_in_ = n_features
        return self

    def transform(self, X):
        if not hasattr(self, "components_"):
            raise RuntimeError("PCA must be fitted before calling transform")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X must have shape (n_samples, {self.n_features_in_})"
            )
        return (X - self.mean_) @ self.components_.T

    def fit_transform(self, X):
        return self.fit(X).transform(X)
