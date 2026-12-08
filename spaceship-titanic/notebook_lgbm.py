#!/usr/bin/env python
# # Spaceship Titanic - what the cabin and the spending tell you
#
# **Abdullah Abdel-karim**
#
# Half the passengers on the ship were transported to another dimension. The
# task is to predict which, and the interesting part is that the two strongest
# signals are not the obvious demographic ones: they are where the passenger's
# cabin was and whether they spent anything on board.
#
# Public score for this model: 0.80593 accuracy.

from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold


def data_dir(slug):
    """Find the folder that holds this competition's files."""
    for train_csv in sorted(Path("/kaggle/input").rglob("train.csv")):
        if slug in str(train_csv):
            return train_csv.parent
    for train_csv in sorted(Path("/kaggle/input").rglob("train.csv")):
        return train_csv.parent
    raise FileNotFoundError("train.csv not found under /kaggle/input")


DATA = data_dir("spaceship-titanic")
print("data folder:", DATA)
train = pd.read_csv(DATA / "train.csv")
test = pd.read_csv(DATA / "test.csv")
y = (train["Transported"] == True).astype(int).values
print(train.shape, test.shape, "transported rate:", round(y.mean(), 3))

# ## The spending signal
#
# A large group of passengers spent exactly zero across all five on-board
# services. Those passengers are transported far more often than the ones who
# spent money - a zero-spend passenger is very likely in cryo sleep, and cryo
# sleep turns out to be one of the cleanest predictors in the data.

spend_cols = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
train["spend"] = train[spend_cols].sum(axis=1)
print(train.groupby(train["spend"] == 0)["Transported"].agg(["count", "mean"]).rename(
    index={True: "spent nothing", False: "spent something"}))
print(train.groupby("CryoSleep")["Transported"].agg(["count", "mean"]))

# ## The cabin signal
#
# Cabin codes look like `B/123/P`: deck, number, side. Deck and side both carry
# information, and the passenger group (the number before the underscore in the
# passenger id) does too - families and travel groups tend to share a fate.

parts = train["Cabin"].str.split("/", expand=True)
train["deck"], train["side"] = parts[0], parts[2]
print(train.groupby("deck")["Transported"].agg(["count", "mean"]).sort_values("mean"))

# ## Model
#
# LightGBM over the demographic columns, the five spending columns, their
# total, a zero-spend flag, cryo sleep, and deck and side.

def features(d):
    d = d.copy()
    parts = d["Cabin"].str.split("/", expand=True)
    d["deck"], d["side"] = parts[0], parts[2]
    d["group"] = d["PassengerId"].str.split("_").str[0].astype(int)
    d["spend"] = d[spend_cols].sum(axis=1)
    d["no_spend"] = (d["spend"] == 0).astype(int)
    d["cryo"] = d["CryoSleep"].map({True: 1, False: 0})
    d["vip"] = d["VIP"].map({True: 1, False: 0})
    for c in ["HomePlanet", "Destination", "deck", "side"]:
        d[c] = d[c].astype("category")
    return d


cols = ["HomePlanet", "cryo", "Destination", "Age", "vip", "RoomService", "FoodCourt",
        "ShoppingMall", "Spa", "VRDeck", "deck", "side", "spend", "no_spend"]
full = pd.concat([features(train)[cols], features(test)[cols]], axis=0)
for c in full.columns:
    if str(full[c].dtype) == "category":
        full[c] = full[c].cat.codes
X, X_test = full.iloc[: len(train)].values, full.iloc[len(train):].values

params = dict(objective="binary", metric="auc", learning_rate=0.05, num_leaves=31,
              min_child_samples=30, feature_fraction=0.85, bagging_fraction=0.85,
              bagging_freq=1, seed=42, n_jobs=4, verbosity=-1)
oof = np.zeros(len(X))
pred = np.zeros(len(X_test))
for fold, (i_tr, i_va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y), 1):
    model = lgb.train(params, lgb.Dataset(X[i_tr], y[i_tr]), num_boost_round=800,
                      valid_sets=[lgb.Dataset(X[i_va], y[i_va])],
                      callbacks=[lgb.early_stopping(60, verbose=False)])
    oof[i_va] = model.predict(X[i_va], num_iteration=model.best_iteration)
    pred += model.predict(X_test, num_iteration=model.best_iteration) / 5
    print(f"fold {fold}: accuracy {accuracy_score(y[i_va], oof[i_va] > 0.5):.4f}")

print("out-of-fold accuracy:", round(accuracy_score(y, (oof > 0.5).astype(int)), 4))
pd.DataFrame({"PassengerId": test["PassengerId"], "Transported": pred > 0.5}).to_csv(
    "/kaggle/working/submission.csv", index=False)
print("wrote submission.csv")
