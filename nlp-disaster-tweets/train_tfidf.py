"""Disaster tweets: TF-IDF bigrams + logistic regression."""
import re

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")


def clean(s):
    s = s.lower()
    s = re.sub(r"http\S+", "", s)
    s = re.sub(r"@\w+", "", s)
    return re.sub(r"[^a-z0-9#\s]", " ", s)


train["t"] = train["text"].fillna("").map(clean)
test["t"] = test["text"].fillna("").map(clean)
pipe = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words="english"),
    LogisticRegression(max_iter=1000, C=2.0),
)
y = train["target"].values
oof = cross_val_predict(pipe, train["t"], y, cv=StratifiedKFold(5, shuffle=True, random_state=42),
                        method="predict_proba")[:, 1]
print("CV F1:", round(f1_score(y, (oof > 0.5).astype(int)), 4))
pipe.fit(train["t"], y)
pd.DataFrame({"id": test["id"], "target": pipe.predict(test["t"]).astype(int)}).to_csv("submission.csv", index=False)
