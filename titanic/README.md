# Titanic - Machine Learning from Disaster

Metric: accuracy. Public score: **0.77511** (first model), 0.77033 (second).

`train_model.py` is the first attempt, `train_lgbm_v2.py` the second. The
second adds what the first was missing: title from the name, deck letter and
cabin count from the cabin, family size and an alone flag, fare per person, and
age filled from the median of the passenger's title and class.

Model: LightGBM, 10-fold cross-validation, out-of-fold AUC 0.874, out-of-fold
accuracy 0.7553.

The second model scored 0.77033 against the first's 0.77511, so the first is
the one that counts. On a 418-row public leaderboard a difference that small is
noise rather than a real regression, but it is a regression all the same and it
is recorded here rather than dropped.
