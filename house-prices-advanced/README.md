# House Prices - Advanced Regression Techniques

Metric: root mean squared error on log price. Best public score: **0.12358**.

Ames, Iowa house sales, 79 raw columns. Features beyond the raw columns:

- total square footage across basement, first and second floor
- total bathrooms, counting half baths as half
- age at sale, and years since the last remodel
- porch area summed across the four porch columns
- overall quality times overall condition, and quality times living area
- living area to lot area ratio
- the ordered quality columns (Ex, Gd, TA, Fa, Po) mapped to numbers, with
  "no basement" and "no garage" as zero rather than missing

`train_lgbm.py` is the single model: LightGBM on a log target, 5-fold
cross-validation, out-of-fold RMSE 0.1296 log, public 0.12358.

`ensemble.py` blends LightGBM with a Ridge on one-hot features and an
ExtraTrees model, weights 0.6/0.2/0.2 chosen on out-of-fold error. Out-of-fold
RMSE 0.1267, which looks like an improvement, but the public score was 0.12360
against 0.12358. A wash, so the single model stays. Kept here because a blend
that does not help is still information.
