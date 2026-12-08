"""Housing Prices (Kaggle Learn users): LightGBM on log SalePrice."""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
y = np.log1p(train["SalePrice"].values)

num = [c for c in train.columns if train[c].dtype != object and c not in ("Id", "SalePrice")]
cat = [c for c in train.columns if train[c].dtype == object]
full = pd.concat([train[num + cat], test[num + cat]], axis=0)
for c in cat:
    full[c] = full[c].astype("category").cat.codes
full = full.fillna(-1)
X, X_test = full.iloc[: len(train)].values, full.iloc[len(train):].values

params = dict(objective="regression", metric="rmse", learning_rate=0.03, num_leaves=15,
              min_child_samples=10, feature_fraction=0.7, bagging_fraction=0.8,
              bagging_freq=1, seed=42, n_jobs=4, verbosity=-1)
oof = np.zeros(len(X)); pred = np.zeros(len(X_test))
for i_tr, i_va in KFold(5, shuffle=True, random_state=42).split(X):
    model = lgb.train(params, lgb.Dataset(X[i_tr], y[i_tr]), num_boost_round=1500,
                      valid_sets=[lgb.Dataset(X[i_va], y[i_va])],
                      callbacks=[lgb.early_stopping(80, verbose=False)])
    oof[i_va] = model.predict(X[i_va], num_iteration=model.best_iteration)
    pred += model.predict(X_test, num_iteration=model.best_iteration) / 5
print("CV RMSE:", round(np.sqrt(mean_squared_error(np.expm1(y), np.expm1(oof))), 1))
pd.DataFrame({"Id": test["Id"], "SalePrice": np.expm1(pred)}).to_csv("submission.csv", index=False)
