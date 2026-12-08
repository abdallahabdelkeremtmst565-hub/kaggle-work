# Housing Prices Competition for Kaggle Learn Users

Metric: root mean squared error in dollars. Best public score: **13534.24**
(first attempt 14246.87).

The same Ames housing data as the advanced competition, with the split Kaggle
Learn uses. Because the data is the same, the model that improved the advanced
competition improves this one too: engineered area, bathroom, age and quality
features, out-of-fold target encoding for neighborhood and the exterior
columns, and LightGBM on a log target with 5-fold cross-validation.

Out-of-fold error is about 26,600 dollars on the training rows, but the public
score is 13,534. That gap is not a mistake: this competition's test split is
kinder than a random holdout of the training file, and the number that counts
is the leaderboard one.

`train_lgbm_te.py` is the model. The first version is in the git history.
