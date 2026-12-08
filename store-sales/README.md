# Store Sales - Time Series Forecasting

Metric: RMSLE. Public score: **0.43927** (previous attempts: 0.51085, then
0.46275).

Daily sales for 1,782 store-family pairs, forecast 16 days ahead.

Version 2 of the feature builder (`build_features_v2.py`, model in
`train_lgbm_v2.py`) adds what moved the score:

- per-pair history as static features: mean and spread of the pair's log sales
  and the share of days it sold nothing, all computed only from data before the
  validation window
- the same lag and rolling features as before: lags at 16, 17, 21 and 28 days
  (nothing shorter is knowable at a 16-day horizon), rolling means over days
  16-30 and 16-45 back, and a rolling standard deviation, all from prefix sums
- promotions on the target date, calendar fields, oil price, and store type,
  cluster, city and state

Validation on the last 16 days of training: RMSLE 0.4162, against 0.43927 on
the leaderboard.

Three things learned here and worth keeping:

1. Predictions must be joined back to the test rows by date, store and family.
   The test file is not sorted the way the pivot is, and a straight row-order
   upload scored 1.15 with the same model.
2. A Tweedie objective, which is usually right for sales counts, was much worse
   here (validation 1.25 against 0.42 on a log target). It was dropped.
3. More leaves is not more accuracy: 255 leaves produced a few wild predictions
   and a validation RMSLE of 2.98 before any clipping, while 127 leaves gave
   0.4162 with nothing clipped.
