# Petals to the Metal - Flower Classification (tpu-getting-started)

Metric: accuracy over 104 flower classes. Chance is 0.0096.

The competition is built for TPUs and gives tfrecords at 192x192. This account
cannot use internet in notebooks, so no pretrained weights, and GPU/TPU need the
same verification, so the model is a small CNN trained from scratch on a CPU.

Version 1: 96x96 inputs, four convolution blocks, eight epochs of 128 steps.
Public score 0.00925, which is chance. The notebook ran cleanly and its
submission was well formed (7,382 rows, ids matching the sample file, 90 of 104
classes used), so that was a model that had not learned, not a broken pipeline.

Version 2 (`cnn_v2.py`): 64x64 inputs, horizontal flip, contrast and zoom
augmentation, twenty epochs of 100 steps, and per-epoch validation accuracy
written to metrics.json. That made the difference visible: validation accuracy
climbed from 0.025 at epoch one to **0.555** at epoch twenty, still improving at
the end.

The lesson is the useful part. A from-scratch CNN on 104 fine-grained classes
needs more epochs than felt reasonable, and writing the validation curve to a
file is what turned "it scored chance" into "it needs more training".

Note for anyone submitting here: this is a code competition. A CSV upload is
rejected; the submission must be the notebook itself, submitted as a code
submission.
