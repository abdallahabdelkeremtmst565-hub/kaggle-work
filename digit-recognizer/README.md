# Digit Recognizer

Metric: accuracy. Public score: **0.91825**.

MNIST digits as flattened 28x28 pixels. Pipeline: scale pixels to 0-1, reduce
to 120 principal components, then multinomial logistic regression. Holdout
accuracy 0.91857.

This is the cheap baseline. A convolutional network is the obvious next step
and would land around 0.99.
