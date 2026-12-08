"""Spaceship Titanic: LightGBM with cabin, group and spending features."""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
y = (train["Transported"] == True).astype(int).values


def features(d):
    d = d.copy()
    parts = d["Cabin"].str.split("/", expand=True)
    d["deck"], d["side"] = parts[0], parts[2]
    d["group"] = d["PassengerId"].str.split("_").str[0].astype(int)
    spend_cols = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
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
oof = np.zeros(len(X)); pred = np.zeros(len(X_test))
for i_tr, i_va in StratifiedKFold(5, shuffle=True, random_state=42).split(X, y):
    model = lgb.train(params, lgb.Dataset(X[i_tr], y[i_tr]), num_boost_round=800,
                      valid_sets=[lgb.Dataset(X[i_va], y[i_va])],
                      callbacks=[lgb.early_stopping(60, verbose=False)])
    oof[i_va] = model.predict(X[i_va], num_iteration=model.best_iteration)
    pred += model.predict(X_test, num_iteration=model.best_iteration) / 5
print("out-of-fold accuracy:", round(accuracy_score(y, (oof > 0.5).astype(int)), 4))
pd.DataFrame({"PassengerId": test["PassengerId"], "Transported": pred > 0.5}).to_csv("submission.csv", index=False)
