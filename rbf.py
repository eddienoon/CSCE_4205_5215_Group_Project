# python file for the written radial basis function
import numpy as np


def rbf_kernel(X, Y=None, gamma=None):
    X = np.asarray(X, dtype=np.float64)
    Y = X if Y is None else np.asarray(Y, dtype=np.float64)
    if gamma is None:
        gamma = 1.0 / X.shape[1]
    X_norm = np.sum(X**2, axis=1).reshape(-1, 1)
    Y_norm = np.sum(Y**2, axis=1).reshape(1, -1)
    sq_dists = X_norm + Y_norm - 2 * X @ Y.T
    sq_dists = np.maximum(sq_dists, 0.0)  # kill tiny negatives from round-off
    return np.exp(-gamma * sq_dists)
