# shared training/prediction code so tuned models == final models
import torch

from logistic import LogisticRegression
from svm import SVM

NUM_CLASSES = 6


def train_logistic(X, y, weight_decay, epochs=1000, lr=0.01, seed=42):
    torch.manual_seed(seed)
    model = LogisticRegression(X.shape[1], NUM_CLASSES)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(epochs):
        optimizer.zero_grad()
        criterion(model(X), y).backward()
        optimizer.step()
    return model


def predict_logistic(model, X):
    with torch.no_grad():
        return model(X).argmax(dim=1).numpy()


def train_rbf_svm(K, y, C, epochs=300, lr=0.05, seed=42, log_every=None):
    torch.manual_seed(seed)
    n = K.shape[0]
    model = SVM(n, NUM_CLASSES)
    criterion = torch.nn.MultiMarginLoss(1)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    # lam = 1 / (2 * C * n_samples * n_classes)
    # n and n_classes normalize for the loss being averaged over samples and classes
    lam = 1.0 / (2.0 * C * n * NUM_CLASSES)

    for epoch in range(epochs):
        optimizer.zero_grad()
        scores = model(K)
        Ka = scores - model.linear.bias  # K @ alpha^T without the bias
        reg = (Ka * model.linear.weight.T).sum()  # alpha^T K alpha, summed over classes
        loss = criterion(scores, y) + lam * reg
        loss.backward()
        optimizer.step()
        if log_every and (epoch % log_every == 0 or epoch == epochs - 1):
            print(f"epoch {epoch:4d}  loss {loss.item():.4f}")
    return model


def predict_svm(model, K_rows):
    with torch.no_grad():
        return model(K_rows).argmax(dim=1).numpy()
