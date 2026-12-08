# Natural Language Processing with Disaster Tweets

Metric: F1 on the positive class. Best public score: **0.80171** (first attempt
0.79987).

Tweets to classify as describing a real disaster or not. Two attempts:

- the first used word n-grams over the tweet text alone
- `train_tfidf_v2.py` adds character n-grams and repeats the keyword column,
  which matters because the keyword is the single strongest hint and it is
  missing on some rows, and it tunes the decision threshold on out-of-fold
  predictions instead of assuming 0.5

Out-of-fold F1 at the tuned threshold (0.43): 0.7705. The public score of
0.80171 is higher than that, which is normal here: the public split is only
about 3,000 rows and F1 is noisy at that size.
