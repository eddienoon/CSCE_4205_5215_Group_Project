import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder, StandardScaler

BASE_URL = "UCI HAR Dataset/"

# get proper labels of features and activities
features = pd.read_csv(f"{BASE_URL}features.txt", sep=r"\s+", header=None)[1]
features = [f"{col}_{i}" for i, col in enumerate(features)]

# load train data
X_train = pd.read_csv(f"{BASE_URL}train/X_train.txt", sep=r"\s+", names=features)
y_train = pd.read_csv(f"{BASE_URL}train/y_train.txt", sep=r"\s+", header=None).squeeze()
s_train = (
    pd.read_csv(f"{BASE_URL}train/subject_train.txt", header=None).squeeze().to_numpy()
)

# load test data
X_test = pd.read_csv(f"{BASE_URL}test/X_test.txt", sep=r"\s+", names=features)
y_test = pd.read_csv(f"{BASE_URL}test/y_test.txt", sep=r"\s+", header=None).squeeze()
s_test = (
    pd.read_csv(f"{BASE_URL}test/subject_test.txt", header=None).squeeze().to_numpy()
)

# standardization
scaler = StandardScaler()
scaler.fit(X_train)
X_tr = scaler.transform(X_train)
X_te = scaler.transform(X_test)

# categorical -> numerical labels
le = LabelEncoder()

y_tr = le.fit_transform(y_train)
y_te = le.transform(y_test)

X_tr_tensor = torch.tensor(X_tr, dtype=torch.float32)
y_tr_tensor = torch.tensor(y_tr, dtype=torch.long)

X_te_tensor = torch.tensor(X_te, dtype=torch.float32)
y_te_tensor = torch.tensor(y_te, dtype=torch.long)


def get_train_data():
    return X_tr, y_tr


def get_test_data():
    return X_te, y_te


def get_train_data_tensor():
    return X_tr_tensor, y_tr_tensor


def get_test_data_tensor():
    return X_te_tensor, y_te_tensor


# participants must not overlap between train and test
assert set(s_train).isdisjoint(set(s_test)), "participant leakage between train/test!"


def get_subjects():
    return s_train, s_test
