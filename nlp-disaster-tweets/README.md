# Natural Language Processing with Disaster Tweets

Metric: F1. Public score: **0.79987**.

Decide whether a tweet is about a real disaster. Pipeline: lowercase, strip
links, mentions and punctuation, then TF-IDF with word bigrams into logistic
regression. Five-fold CV F1 0.750.

A transformer would do better here; this baseline is the honest starting point.
