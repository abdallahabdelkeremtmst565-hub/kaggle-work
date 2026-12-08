# Spaceship Titanic

Metric: accuracy. Best public score: **0.80593**.

Passengers are transported to another dimension or not; predict which. Features
built from the raw columns: home planet, destination, cryo sleep, VIP, age, the
five on-board spending columns and their total, whether the passenger spent
anything at all, plus the deck and side parsed out of the cabin string.

Model: LightGBM, 5-fold cross-validation, holdout accuracy 0.806. Published as
a notebook:
https://www.kaggle.com/code/abdallahabdelkerem/spaceship-titanic-abdullah-abdel-karim

`train_lgbm_v2.py` adds group features (group size, group mean spend, share of
the group that spent nothing, group mean age, share in cryo sleep), cabin
number as a number, and how many passengers share the cabin. Out-of-fold
accuracy rose to 0.8127 but the public score fell to 0.80149, so the first
model keeps the best score. On 4,277 test rows a difference that size is noise,
and it is recorded as a miss rather than dropped.

Note for anyone reusing the code: the competition data does not always mount at
`/kaggle/input/<slug>`. The notebook version searches `/kaggle/input` for the
folder that actually holds `train.csv`.
