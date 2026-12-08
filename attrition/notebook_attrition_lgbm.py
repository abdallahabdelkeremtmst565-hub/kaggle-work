#!/usr/bin/env python
# %% [markdown]
# # Predicting Employee Attrition - a LightGBM baseline
#
# **Abdullah Abdel-karim**
#
# Kaggle Playground Series, Season 6 Episode 12. Target: probability that an
# employee leaves (`attrition`), scored on ROC AUC.
#
# This notebook is the baseline I use as a reference point: plain LightGBM on
# the raw features, five-fold cross-validation, no tuning beyond a sensible
# learning rate and leaf size. Everything is reproducible from the competition
# data alone.

# %%
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

DATA = "/kaggle/input/playground-series-s6e12"
train = pd.read_csv(f"{DATA}/train.csv")
test = pd.read_csv(f"{DATA}/test.csv")
print(train.shape, test.shape)
train.head()

# %% [markdown]
# ## What the data looks like
#
# 29 columns: numeric workplace measures (burnout, engagement, manager support,
# income, tenure), a few categorical fields (department, job role, education),
# and one boolean. The target is roughly one in six employees leaving.

# %%
y = (train["attrition"] == "Yes").astype(int).values
print("attrition rate:", round(y.mean(), 4))
num = train.select_dtypes(include=[np.number]).columns.drop("id")
print(train[num].describe().T[["mean", "std", "min", "max"]].round(2).head(12))

# %% [markdown]
# ## Preparing the features
#
# Categoricals are label encoded. I fit the encoding on train and test together
# so an unseen category in the test split cannot shift the codes.

# %%
feat = train.drop(columns=["attrition"])
ids = test["id"].values
full = pd.concat([feat.drop(columns=["id"]), test.drop(columns=["id"])], axis=0)
for c in full.columns:
    if full[c].dtype == object or full[c].dtype == bool:
        full[c] = full[c].astype("category").cat.codes.astype("int16")
X = full.iloc[: len(feat)].reset_index(drop=True)
X_test = full.iloc[len(feat) :].reset_index(drop=True)

# %% [markdown]
# ## Five-fold cross-validation

# %%
params = dict(
    objective="binary",
    metric="auc",
    learning_rate=0.05,
    num_leaves=63,
    min_child_samples=100,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    seed=42,
    n_jobs=4,
    verbosity=-1,
)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof = np.zeros(len(X))
pred = np.zeros(len(X_test))
best_iters = []

for fold, (i_tr, i_va) in enumerate(skf.split(X, y), 1):
    model = lgb.train(
        params,
        lgb.Dataset(X.iloc[i_tr], y[i_tr]),
        num_boost_round=2000,
        valid_sets=[lgb.Dataset(X.iloc[i_va], y[i_va])],
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )
    oof[i_va] = model.predict(X.iloc[i_va], num_iteration=model.best_iteration)
    pred += model.predict(X_test, num_iteration=model.best_iteration) / 5
    best_iters.append(model.best_iteration)
    print(f"fold {fold}: AUC {roc_auc_score(y[i_va], oof[i_va]):.5f} "
          f"({model.best_iteration} trees)")

cv = roc_auc_score(y, oof)
print(f"\nOut-of-fold AUC: {cv:.5f}")

# %% [markdown]
# ## Which features carry the signal
#
# Burnout and engagement dominate, followed by manager support and salary
# growth. That reads the way you would expect: how people feel about the job
# and how they are managed matter more than raw tenure.

# %%
gain = pd.Series(model.feature_importance("gain"), index=X.columns)
print(gain.sort_values(ascending=False).head(10).round(0))

# %%
submission = pd.DataFrame({"id": ids, "attrition": pred})
submission.to_csv("submission.csv", index=False)
print(submission.shape)
submission.head()
