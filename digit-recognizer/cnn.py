#!/usr/bin/env python
# # Digit Recognizer - a small CNN
#
# **Abdullah Abdel-karim**
#
# A convolutional network over the 28x28 grayscale digit images. My earlier
# submission on this competition was a linear model on 120 principal
# components (0.91825); a small CNN sees the strokes directly and should do
# better.
#
# The network is deliberately tiny: two convolution blocks, one hidden layer,
# four epochs, CPU only.

import traceback
from pathlib import Path

import numpy as np
import pandas as pd


def data_dir(slug):
    """Find the folder that holds this competition's files."""
    for train_csv in sorted(Path("/kaggle/input").rglob("train.csv")):
        if slug in str(train_csv):
            return train_csv.parent
    for train_csv in sorted(Path("/kaggle/input").rglob("train.csv")):
        return train_csv.parent
    raise FileNotFoundError("train.csv not found under /kaggle/input")


def run():
    np.random.seed(42)
    DATA = data_dir("digit-recognizer")
    print("data folder:", DATA)

    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    y = train["label"].values.astype(np.int64)
    X = train.drop(columns=["label"]).values.astype(np.float32) / 255.0
    X_test = test.values.astype(np.float32) / 255.0
    print("train", X.shape, "test", X_test.shape)
    print("test columns:", list(test.columns)[:5], "total", len(test.columns))

    # Hold out 10% so the printed accuracy is an honest estimate.
    rng = np.random.RandomState(42)
    idx = rng.permutation(len(X))
    n_val = int(0.1 * len(X))
    val_idx, tr_idx = idx[:n_val], idx[n_val:]

    try:
        import torch
        print("torch", torch.__version__)
        preds, val_acc = cnn(X, y, X_test, tr_idx, val_idx)
    except Exception as e:
        print("CNN path unavailable:", type(e).__name__, e)
        preds, val_acc = mlp(X, y, X_test, tr_idx, val_idx)

    print("validation accuracy:", round(val_acc, 4))
    # The id column comes from the test file when it is there, otherwise from
    # the sample submission, which always carries it.
    if "ImageId" in test.columns:
        ids = test["ImageId"].values
    else:
        ids = pd.read_csv(DATA / "sample_submission.csv").iloc[:, 0].values
    pd.DataFrame({"ImageId": ids, "Label": preds}).to_csv(
        "/kaggle/working/submission.csv", index=False)
    print("wrote submission.csv", preds.shape)


def cnn(X, y, X_test, tr_idx, val_idx):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(42)
    torch.set_num_threads(4)

    X3 = X.reshape(-1, 1, 28, 28)
    X3_test = X_test.reshape(-1, 1, 28, 28)
    X_tr = torch.tensor(X3[tr_idx]); y_tr = torch.tensor(y[tr_idx])
    X_va = torch.tensor(X3[val_idx]); y_va = torch.tensor(y[val_idx])
    X_te = torch.tensor(X3_test)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
            self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
            self.fc1 = nn.Linear(32 * 7 * 7, 128)
            self.fc2 = nn.Linear(128, 10)
            self.drop = nn.Dropout(0.25)

        def forward(self, x):
            x = F.max_pool2d(F.relu(self.conv1(x)), 2)
            x = F.max_pool2d(F.relu(self.conv2(x)), 2)
            x = x.flatten(1)
            x = self.drop(F.relu(self.fc1(x)))
            return self.fc2(x)

    model = Net()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    for epoch in range(1, 5):
        model.train()
        perm = torch.randperm(len(X_tr))
        total = 0.0
        for i in range(0, len(X_tr), 128):
            b = perm[i:i + 128]
            opt.zero_grad()
            loss = loss_fn(model(X_tr[b]), y_tr[b])
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        model.eval()
        with torch.no_grad():
            acc = (model(X_va).argmax(1) == y_va).float().mean().item()
        print(f"epoch {epoch}: train loss {total / len(X_tr):.4f}, val accuracy {acc:.4f}")

    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X_te), 512):
            out.append(model(X_te[i:i + 512]).argmax(1).numpy())
    return np.concatenate(out), acc


def mlp(X, y, X_test, tr_idx, val_idx):
    from sklearn.neural_network import MLPClassifier

    clf = MLPClassifier(hidden_layer_sizes=(256,), batch_size=128, max_iter=40,
                        early_stopping=True, n_iter_no_change=4, random_state=42)
    clf.fit(X[tr_idx], y[tr_idx])
    val_acc = (clf.predict(X[val_idx]) == y[val_idx]).mean()
    return clf.predict(X_test), val_acc


if __name__ == "__main__":
    try:
        run()
    except Exception:
        Path("/kaggle/working/error.txt").write_text(traceback.format_exc())
        raise
