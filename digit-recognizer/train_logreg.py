"""Digit Recognizer baseline: PCA(120) + logistic regression.

Reads train.csv and test.csv from the competition Data page and writes
submission.csv. Holdout accuracy ~0.9186, public 0.91825.
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
y = train["label"].values
X = train.drop(columns=["label"]).values.astype("float32") / 255.0
X_test = test.values.astype("float32") / 255.0

pca = PCA(n_components=120, random_state=42).fit(np.vstack([X, X_test]))
Xp, Xtp = pca.transform(X), pca.transform(X_test)

Xa, Xb, ya, yb = train_test_split(Xp, y, test_size=0.1, random_state=42, stratify=y)
check = LogisticRegression(max_iter=300, n_jobs=4).fit(Xa, ya)
print("holdout accuracy:", round(accuracy_score(yb, check.predict(Xb)), 5))

model = LogisticRegression(max_iter=300, n_jobs=4).fit(Xp, y)
pred = model.predict(Xtp)
pd.DataFrame({"ImageId": np.arange(1, len(pred) + 1), "Label": pred}).to_csv(
    "submission.csv", index=False
)
print("wrote submission.csv", len(pred), "rows")
