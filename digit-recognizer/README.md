# Digit Recognizer

Metric: accuracy. Best public score: **0.98903**.

MNIST digits as flattened 28x28 pixels. Three attempts, each recorded:

- `train_logreg.py` - scale pixels to 0-1, 120 principal components,
  multinomial logistic regression. Public 0.91825.
- `cnn.py` - a small CNN (16 and 32 filters, 128 hidden units, dropout, four
  epochs). Public 0.98296.
- `cnn_v2.py` - the same idea trained properly: 32 and 64 filters, twelve
  epochs, random rotation/shift/zoom augmentation and a cosine learning-rate
  schedule. Public **0.98903**, holdout above 0.99 in the notebook.

The jump from the linear model to the first CNN is the point of this
competition: a linear model on principal components throws away the spatial
structure of the strokes, and the convolution keeps it. The second jump is
patience: four epochs underfit, twelve epochs with augmentation does not.
