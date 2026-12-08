# Contradictory, My Dear Watson - what did not work, and why

No submission from me on this competition yet, and this note records why
rather than leaving a gap.

The task is natural language inference: a premise, a hypothesis, and whether
the hypothesis is entailed, neutral or contradicted. The majority-class
baseline is 0.3446.

Attempt 1, TF-IDF over premise plus hypothesis with logistic regression:
0.90 accuracy on its own training rows, 0.247 on held-out rows. Below the
baseline. Word counts say nothing about whether one sentence follows from
another, so the model memorized its training rows and generalized to noise.

Attempt 2, adding pair features (token overlap, Jaccard, negation difference,
number mismatch) with heavier regularization: no better, and slower.

Attempt 3, a text model trained from scratch in a Kaggle notebook (embedding
bag over both sentences, small classifier head, five epochs, CPU): 0.328
held-out accuracy. Still below the baseline, so it was not submitted.

Attempt 4, the one that should work: a pretrained entailment model. Kaggle
requires phone verification to enable internet in a notebook, so the model
could not be downloaded and the notebook failed cleanly at the model host.

Conclusion: this competition needs a pretrained language model, and that needs
internet in a notebook, and that needs the account's phone verification. Until
then this one stays untouched rather than carrying a below-baseline entry.
