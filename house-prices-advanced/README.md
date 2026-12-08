# House Prices - Advanced Regression Techniques

Metric: root mean squared error on price. Public score: **0.12358** (ranked by
log error, so the leaderboard number is on log prices).

Ames, Iowa house sales, 79 raw columns. What the model uses beyond the raw
columns:

- total square footage across basement, first and second floor
- total bathrooms, counting half baths as half
- age at sale, and years since the last remodel
- porch area summed across the four porch columns
- overall quality times overall condition, and quality times living area
- living area to lot area ratio, and flags for a pool or a second floor
- the ordered quality columns (Ex, Gd, TA, Fa, Po) mapped to numbers, with
  "no basement" and "no garage" as zero rather than missing

Model: LightGBM on a log target, 5-fold cross-validation, out-of-fold RMSE
0.1296 log (about 27,700 dollars). The public score is better than the
out-of-fold estimate, which happens on this competition because the public
leaderboard is a small slice.

`train_lgbm.py` is the whole thing, no data files needed beyond the
competition's own.
