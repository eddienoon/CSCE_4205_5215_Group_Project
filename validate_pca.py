"""Numerical validation of pca.PCA against scikit-learn."""

import numpy as np
from sklearn.decomposition import PCA as SklearnPCA

from pca import PCA


def main():
    rng = np.random.default_rng(2026)
    # Distinct singular values make component-by-component comparison stable.
    left, _ = np.linalg.qr(rng.normal(size=(180, 40)))
    right, _ = np.linalg.qr(rng.normal(size=(40, 40)))
    singular_values = np.linspace(12.0, 0.5, 40)
    X = left @ np.diag(singular_values) @ right.T
    X += rng.normal(size=(1, 40)) * 3.0  # nonzero mean tests centering

    for k in (1, 2, 5, 20, 40):
        ours = PCA(k).fit(X)
        reference = SklearnPCA(n_components=k, svd_solver="full").fit(X)
        # SVD signs are arbitrary. Align each direction before comparing scores.
        signs = np.sign(np.sum(ours.components_ * reference.components_, axis=1))
        signs[signs == 0] = 1
        np.testing.assert_allclose(
            ours.components_, reference.components_ * signs[:, None], atol=1e-10
        )
        np.testing.assert_allclose(
            ours.transform(X), reference.transform(X) * signs[None, :], atol=1e-9
        )
        np.testing.assert_allclose(
            ours.explained_variance_ratio_, reference.explained_variance_ratio_,
            rtol=1e-10, atol=1e-12
        )
        print(f"k={k:2d}: components, scores, and variance agree with scikit-learn")

    try:
        PCA(0)
    except ValueError:
        pass
    else:
        raise AssertionError("PCA(0) should fail")
    print("PCA validation passed")


if __name__ == "__main__":
    main()
