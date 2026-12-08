#!/usr/bin/env python
# # Digit Recognizer - a small CNN, trained longer
#
# **Abdullah Abdel-karim**
#
# 28x28 handwritten digits. My first submission here was a linear model on 120
# principal components (0.91825), then a small CNN for four epochs (0.98296).
# This version keeps the same network and trains it properly: twelve epochs with
# random small rotations, shifts and zooms, which is the cheapest way to stop a
# small CNN from memorizing 42,000 images.

import traceback
from pathlib import Path

import numpy as np
import pandas as pd


def data_dir(slug):
    for f in sorted(Path("/kaggle/input").rglob("train.csv")):
        if slug in str(f):
            return f.parent
    for f in sorted(Path("/kaggle/input").rglob("train.csv")):
        return f.parent
    raise FileNotFoundError("train.csv not found")


def run():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torchvision.transforms as T

    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(4)
    DATA = data_dir("digit-recognizer")
    print("data folder:", DATA, "torch", torch.__version__, flush=True)

    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    y = train["label"].values.astype(np.int64)
    X = train.drop(columns=["label"]).values.astype(np.float32) / 255.0
    X_test = test.values.astype(np.float32) / 255.0
    print("train", X.shape, "test", X_test.shape, flush=True)

    rng = np.random.RandomState(42)
    idx = rng.permutation(len(X))
    n_val = int(0.1 * len(X))
    val_idx, tr_idx = idx[:n_val], idx[n_val:]

    X3 = X.reshape(-1, 1, 28, 28)
    X_tr = torch.tensor(X3[tr_idx]); y_tr = torch.tensor(y[tr_idx])
    X_va = torch.tensor(X3[val_idx]); y_va = torch.tensor(y[val_idx])
    X_te = torch.tensor(X_test.reshape(-1, 1, 28, 28))

    augment = T.Compose([T.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1))])

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
            self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
            self.fc1 = nn.Linear(64 * 7 * 7, 128)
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
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=12)
    loss_fn = nn.CrossEntropyLoss()
    for epoch in range(1, 13):
        model.train()
        perm = torch.randperm(len(X_tr))
        total = 0.0
        for i in range(0, len(X_tr), 128):
            b = perm[i:i + 128]
            xb = augment(X_tr[b])
            opt.zero_grad()
            loss = loss_fn(model(xb), y_tr[b])
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        sched.step()
        model.eval()
        with torch.no_grad():
            acc = (model(X_va).argmax(1) == y_va).float().mean().item()
        print(f"epoch {epoch}: loss {total / len(X_tr):.4f}, val accuracy {acc:.4f}", flush=True)

    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X_te), 512):
            out.append(model(X_te[i:i + 512]).argmax(1).numpy())
    preds = np.concatenate(out)
    if "ImageId" in test.columns:
        ids = test["ImageId"].values
    else:
        ids = pd.read_csv(DATA / "sample_submission.csv").iloc[:, 0].values
    pd.DataFrame({"ImageId": ids, "Label": preds}).to_csv("/kaggle/working/submission.csv", index=False)
    print("wrote submission.csv", preds.shape, flush=True)


if __name__ == "__main__":
    try:
        run()
    except Exception:
        Path("/kaggle/working/error.txt").write_text(traceback.format_exc())
        raise
