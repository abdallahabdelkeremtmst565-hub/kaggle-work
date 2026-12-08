# Housing Prices Competition for Kaggle Learn Users

Metric: root mean squared error. Public score: **14246.87**.

The Ames housing data: 79 explanatory variables for 1,460 houses. Model:
LightGBM on the log of SalePrice, numeric columns as they are, categorical
columns label encoded, 5-fold cross-validation.

This is the same data as the main House Prices competition, at a smaller size -
a good place to test feature handling before scaling up.
