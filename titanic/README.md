# Titanic - Machine Learning from Disaster

Metric: accuracy. Public score: **0.77511**.

Classic starter competition. Features built from the raw columns: sex, class,
age (median-filled), fare, embarked, family size, travelling alone, whether a
cabin was recorded, and the title parsed out of the name (Mr / Mrs / Miss /
Master / rare).

Model: LightGBM, 5-fold cross-validation, out-of-fold AUC 0.856. Survived is
predicted at a 0.5 probability cut.

Run: `python train_lgbm.py` with `train.csv` and `test.csv` in the same folder.
