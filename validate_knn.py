# check the written knn against sklearn's brute-force knn (should be 100% agreement)
import numpy as np
from sklearn.neighbors import KNeighborsClassifier

from data import get_test_data, get_train_data
from knn import KNN, predict_for_many_k

K_GRID = [1, 3, 5, 7, 9, 11, 15, 21, 31]

X_train, y_train = get_train_data()
X_test, y_test = get_test_data()

many_k = predict_for_many_k(X_test, X_train, y_train, K_GRID)
for k in K_GRID:
    ours = KNN(k=k).fit(X_train, y_train).predict(X_test)
    ref = KNeighborsClassifier(n_neighbors=k, algorithm="brute").fit(X_train, y_train)
    agree = np.mean(ours == ref.predict(X_test))
    print(
        f"k={k:<3d} agreement with sklearn {agree:.4f} | "
        f"many-k matches: {np.array_equal(ours, many_k[k])}",
        flush=True,
    )
