# Spaceship Titanic

Metric: accuracy. Public score: **0.80593**.

Passengers are transported to another dimension or not; predict which. Features
built from the raw columns: home planet, destination, cryo sleep, VIP, age, the
five on-board spending columns and their total, whether the passenger spent
anything at all, plus the deck and side parsed out of the cabin string.

Model: LightGBM, 5-fold cross-validation, holdout accuracy 0.806.

Two things the data says out loud: passengers who spent nothing on board are
transported far more often (they are likely in cryo sleep), and cabin deck
separates the classes more cleanly than home planet does.

`notebook_lgbm.py` is the notebook version, published on Kaggle:
https://www.kaggle.com/code/abdallahabdelkerem/spaceship-titanic-abdullah-abdel-karim
Its own run scored the same 0.80593 (submission ref 59526285), so the notebook
and the local script agree.

Note for anyone reusing the code: the competition data does not always mount at
`/kaggle/input/<slug>`. The helper at the top of the notebook searches
`/kaggle/input` for the folder that actually holds `train.csv`.
