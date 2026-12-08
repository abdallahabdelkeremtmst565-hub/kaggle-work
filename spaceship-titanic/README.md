# Spaceship Titanic

Metric: accuracy. Public score: **0.80593**.

Passengers are transported to another dimension or not; predict which. Features
built from the raw columns: home planet, destination, cryo sleep, VIP, age, the
five on-board spending columns and their total, whether the passenger spent
anything at all, plus the deck and side parsed out of the cabin string.

Model: LightGBM, 5-fold cross-validation, holdout accuracy 0.806.
