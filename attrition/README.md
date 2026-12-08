# Predicting Employee Attrition (Playground S6E12)

Metric: ROC AUC. Best public score: **0.83644** (submission ref 59523096).

A synthetic HR table, about 700k training rows. Three attempts:

- `train_lgbm.py` - LightGBM on the raw columns, 5-fold CV. Public 0.83644.
- a second version with interaction features: public 0.83612, slightly worse.
- `train_lgbm_v3.py` - ratio and stress features: income per job level, income
  per year worked, promotion stagnation, salary hike times tenure, burnout
  times engagement, burnout minus work-life balance, overtime share, prior
  companies per year worked, commute per income, training hours per year.
  4-fold out-of-fold AUC 0.8348, public 0.83621.

The first version is still the best public score. The engineered features look
sensible but they do not beat plain columns on this data, and that is written
down rather than hidden.
