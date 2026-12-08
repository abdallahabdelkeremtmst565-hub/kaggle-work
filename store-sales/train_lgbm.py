"""Store Sales: LightGBM with lag and rolling features."""
import numpy as np
import pandas as pd
import lightgbm as lgb

train = pd.read_csv("train.csv", parse_dates=["date"])
test = pd.read_csv("test.csv", parse_dates=["date"])
train["key"] = train["store_nbr"].astype(str) + "_" + train["family"]
test["key"] = test["store_nbr"].astype(str) + "_" + test["family"]

s = train.set_index(["key", "date"])["sales"].sort_index()
g = s.groupby(level=0)
lag7 = g.shift(7).rename("lag7")
roll7 = g.apply(lambda x: x.shift(1).rolling(7).mean()).reset_index(level=0, drop=True).rename("roll7")
train = train.merge(pd.concat([lag7, roll7], axis=1).reset_index(), on=["key", "date"], how="left")

recent = train[train["date"] >= "2017-04-15"].copy()
last_sales = (train.sort_values("date").groupby("key").tail(1)[["key", "sales"]]
              .rename(columns={"sales": "lastsales"}))
test = test.merge(last_sales, on="key", how="left")
test["lag7"] = test["lastsales"]
test["roll7"] = test["lastsales"]

cols = ["store_nbr", "family", "onpromotion", "dow", "month", "day", "lag7", "roll7"]
for d in (recent, test):
    d["dow"] = d["date"].dt.dayofweek
    d["month"] = d["date"].dt.month
    d["day"] = d["date"].dt.day
allf = pd.concat([recent[cols], test[cols]])
allf["family"] = allf["family"].astype("category").cat.codes
X = allf.iloc[: len(recent)].values.astype("float32")
X_test = allf.iloc[len(recent):].values.astype("float32")
y = np.log1p(recent["sales"].values)

params = dict(objective="regression", metric="rmse", learning_rate=0.1, num_leaves=127,
              min_child_samples=50, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, seed=42, n_jobs=4, verbosity=-1)
model = lgb.train(params, lgb.Dataset(X, y), num_boost_round=350)
pred = np.clip(np.expm1(model.predict(X_test)), 0, None)
pd.DataFrame({"id": test["id"], "sales": pred}).to_csv("submission.csv", index=False)
print("rows:", len(pred), "mean:", round(float(pred.mean()), 2))
