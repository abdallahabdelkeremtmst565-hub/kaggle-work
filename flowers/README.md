# Petals to the Metal - Flower Classification (tpu-getting-started)

Metric: accuracy over 104 flower classes. Public score: **0.00925**, which is
chance (1/104 = 0.0096). Recorded as the poor result it is.

The competition is built for TPUs and gives tfrecords at 192x192. This account
cannot use internet in notebooks, so no pretrained weights, and GPU/TPU need
the same verification, so the model is a small CNN trained from scratch on a
CPU.

Version 1 (`cnn.py` in the notebook history): 96x96 inputs, four convolution
blocks, eight epochs of 128 steps. Scored chance. It ran cleanly and its
submission was well formed (7,382 rows, ids matching the sample file, 90 of 104
classes used), so the failure is training, not plumbing: a from-scratch CNN on
104 fine-grained classes needs far more epochs than that.

Version 2 (`cnn_v2.py`): 64x64 inputs, horizontal flip, contrast and zoom
augmentation, twenty epochs, and per-epoch validation accuracy written to
metrics.json so the next run can see whether it is learning rather than
inferring from the score.

Note for anyone submitting here: this is a code competition. A CSV upload is
rejected; the submission must be the notebook itself, submitted as a code
submission.
