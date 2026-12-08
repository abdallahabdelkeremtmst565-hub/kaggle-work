# Digit Recognizer

Metric: accuracy. Public score: **0.98296**.

MNIST digits as flattened 28x28 pixels. Two attempts:

- `train_logreg.py` - scale pixels to 0-1, reduce to 120 principal components,
  multinomial logistic regression. Public 0.91825, holdout 0.91857.
- `cnn.py` - a small convolutional network: two convolution blocks (16 and 32
  filters, 3x3, max pooling), one hidden layer of 128, dropout 0.25, four
  epochs of Adam at 1e-3, CPU only. Public **0.98296**, holdout 0.9838. This is
  the one on the leaderboard.

The gap is the point: a linear model on principal components throws away the
spatial structure of the strokes, and the convolution keeps it.
