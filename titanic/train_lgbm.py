"""Titanic: LightGBM with title, family and cabin features.

Reads train.csv and test.csv from the competition Data page and writes
submission.csv. Out-of-fold AUC 0.856, public accuracy 0.77511.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")


def features(d):
    d = d.copy()
    d["Sex"] = d["Sex"].map({"male": 0, "female": 1})
    d["Embarked"] = d["Embarked"].fillna("S").map({"S": 0, "C": 1, "Q": 2})
    d["Fare"] = d["Fare"].fillna(train["Fare"].median())
    d["Age"] = d["Age"].fillna(train["Age"].median())
    d["FamilySize"] = d["SibSp"] + d["Parch"] + 1
    d["IsAlone"] = (d["FamilySize"] == 1).astype(int)
    d["CabinKnown"] = d["Cabin"].notna().astype(int)
    title = d["Name"].str.extract(r",\s*([^\.]+)\.")[0]
    d["Title"] = title.map(lambda x: x if x in ("Mr", "Mrs", "Miss", "Master") else "Rare")
    d["Title"] = d["Title"].astype("category").cat.codes
    return d[[
        "Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked",
        "FamilySize", "IsAlone", "CabinKnown", "Title",
    ]]


X, X_test = features(train), features(test)
y = train["Survived"].values

params = dict(
    objective="binary", metric="auc", learning_rate=0.03, num_leaves=15,
    min_child_samples=15, feature_fraction=0.85, bagging_fraction=0.85,
    bagging_freq=1, seed=42, n_jobs=4, verbosity=-1,
)

oof = np.zeros(len(X))
pred = np.zeros(len(X_test))
for i_tr, i_va in StratifiedKFold(5, shuffle=True, random_state=42).split(X, y):
    model = lgb.train(
        params, lgb.Dataset(X.iloc[i_tr], y[i_tr]), num_boost_round=600,
        valid_sets=[lgb.Dataset(X.iloc[i_va], y[i_va])],
        callbacks=[lgb.early_stopping(60, verbose=False)],
    )
    oof[i_va] = model.predict(X.iloc[i_va], num_iteration=model.best_iteration)
    pred += model.predict(X_test, num_iteration=model.best_iteration) / 5

print("out-of-fold AUC:", round(roc_auc_score(y, oof), 4))
pd.DataFrame({"PassengerId": test["PassengerId"], "Survived": (pred > 0.5).astype(int)}).to_csv(
    "submission.csv", index=False
)
print("wrote submission.csv")
