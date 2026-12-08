# Predicting Employee Attrition - Playground Series S6E12

Metric: ROC AUC. Public score: **0.83644**.

The target is the probability that an employee leaves. 29 features, mostly
workplace measures: burnout, engagement, manager support, salary growth,
tenure, overtime.

Model: LightGBM, 63 leaves, learning rate 0.05, bagging and feature sampling at
0.8. The script tunes the number of trees on a 15% holdout (AUC 0.83579) and
then refits on all rows.

What carries the signal: burnout score and engagement score dominate, then
manager support and salary hike. Tenure features matter far less, which is the
interesting part - how people feel about the job predicts leaving better than
how long they have been there.

Run: `python train_lgbm.py` with `train.csv` and `test.csv` in the same folder
(from the competition's Data page).
