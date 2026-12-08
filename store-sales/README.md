# Store Sales - Time Series Forecasting

Metric: RMSLE. Public score: **0.46275** (first attempt 0.51085).

Daily sales for 1,782 store-family pairs, forecast 16 days ahead. The first
attempt was a weak model; this one is built the way the problem wants:

- the sales series pivoted to one column per store-family pair, in log space
- lag features at 16, 17, 21 and 28 days, because the forecast horizon is 16
  days and anything shorter would not be available at prediction time
- rolling means over days 16-30 and 16-45 back, plus a rolling standard
  deviation, computed with prefix sums so the whole matrix stays small
- promotions for the target date, day of week, day of month, month, day of
  year, week number, and the oil price of the day
- static store features: type, cluster, city, state

Model: LightGBM, about 1.0M training rows, validated on the last 16 days of
training data: RMSLE 0.4201 there against 0.46275 on the leaderboard.

Two lessons in this folder. The leaderboard score only moves if the
predictions are joined back to the right rows: the test file is not sorted by
date and store, so the first upload scored 1.15 purely from mismatched rows.
And the model rarely predicts a true zero (0.1% of predictions against 14.6%
zeros in the data), which is where the remaining RMSLE is.

`build_features.py` makes the feature matrices, `train_lgbm.py` trains and
writes the submission.
