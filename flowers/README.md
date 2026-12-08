# Petals to the Metal - Flower Classification (tpu-getting-started)

Metric: accuracy over 104 flower classes. Chance is 0.0096. Best public score:
**0.44874**.

The competition is built for TPUs and gives tfrecords at 192x192. This account
cannot use internet in notebooks, so no pretrained weights, and GPU/TPU need the
same verification, so the model is a small CNN trained from scratch on a CPU.

Three versions, and the middle one is the useful lesson.

- Version 1: 96x96, four convolution blocks, eight epochs. Public 0.00925,
  chance. Not enough training.
- Version 2 (`cnn_v2.py`): 64x64, flip/contrast/zoom augmentation, twenty
  epochs, per-epoch validation accuracy written to metrics.json. Validation
  accuracy climbed from 0.025 to **0.555** and was still rising. Public score
  was still 0.00810, below chance.
- Version 3 (`cnn_v3.py`): same model, with the submission built correctly.
  Public **0.44874**, up from chance.

The version 2 score was a row-order bug, not a model problem: predictions were
assigned to the sample submission by position, and the test tfrecords are not in
the same order as that file. The fix is to read each record's own id out of the
tfrecord, join on it, and print how many rows fail to match. That is the second
time today the same mistake bit me (Store Sales had it too), so the rule is now
explicit: never assign predictions by row order, always join on an id and check
the join.

Note for anyone submitting here: this is a code competition. A CSV upload is
rejected; the submission must be the notebook itself, submitted as a code
submission.
