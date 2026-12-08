# Kaggle work - Abdullah Abdel-karim

My Kaggle work, one folder per competition. Every folder has the code that
produced the submission and a short note on what it scored.

Kaggle profile: https://www.kaggle.com/abdallahabdelkerem

## Results

| Competition | Metric | Public score | Folder |
|---|---|---|---|
| Titanic - Machine Learning from Disaster | accuracy | 0.77511 (v2: 0.77033) | [titanic](titanic) |
| Predicting Employee Attrition (Playground S6E12) | ROC AUC | 0.83644 (v3: 0.83621) | [attrition](attrition) |
| Digit Recognizer | accuracy | 0.98903 | [digit-recognizer](digit-recognizer) |
| Spaceship Titanic | accuracy | 0.80593 | [spaceship-titanic](spaceship-titanic) |
| Housing Prices Competition for Kaggle Learn Users | RMSE | 13534.24 | [housing-prices](housing-prices) |
| House Prices - Advanced Regression Techniques | RMSE (log) | 0.12199 | [house-prices-advanced](house-prices-advanced) |
| NLP with Disaster Tweets | F1 | 0.80171 | [nlp-disaster-tweets](nlp-disaster-tweets) |
| Store Sales - Time Series Forecasting | RMSLE | 0.43927 | [store-sales](store-sales) |
| Petals to the Metal (flower classification) | accuracy | 0.00925 v1 (chance), v2 pending | [flowers](flowers) |

## Published notebooks

| Notebook | What it does | Score |
|---|---|---|
| [attrition-lightgbm-abdullah-abdel-karim](https://www.kaggle.com/code/abdallahabdelkerem/attrition-lightgbm-abdullah-abdel-karim) | LightGBM on the employee attrition playground set | 0.83644 |
| [spaceship-titanic-abdullah-abdel-karim](https://www.kaggle.com/code/abdallahabdelkerem/spaceship-titanic-abdullah-abdel-karim) | cabin and on-board spending signals, LightGBM | 0.80593 |
| [digit-recognizer-cnn-abdullah-abdel-karim](https://www.kaggle.com/code/abdallahabdelkerem/digit-recognizer-cnn-abdullah-abdel-karim) | small CNN over 28x28 digits | 0.98296 |

## Dataset analyses

| Analysis | Question | Folder |
|---|---|---|
| Data Science Job Salaries (607 records, 2020-2022) | What do data roles pay, and what moves the number | [datasets/data-science-salaries](datasets/data-science-salaries) |
| Netflix catalogue (8,807 titles, snapshot to 2021) | How the catalogue grew, what it is made of, where it comes from | [datasets/netflix-catalogue](datasets/netflix-catalogue) |

## How the work runs

Plain Python: pandas for the data, LightGBM or scikit-learn for the models,
cross-validation before anything is submitted. Each folder's README says what
the model is and what it scored. No data files are committed here; every
competition page carries its own data.
