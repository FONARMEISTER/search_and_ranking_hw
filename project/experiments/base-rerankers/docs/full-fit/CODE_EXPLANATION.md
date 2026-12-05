# Final GTE fit and export

Use project/experiments/compact-rerankers/run.py with --model gte-base and --mode fit-full, followed by --mode submit-full. Both commands take the competition data directory as their positional argument. Use the existing GTE environment and --device mps to reuse the measured runtime's frozen activations.

fit-full loads the pinned pretrained network and a fresh copy of its original final feedforward block and ranking head. It verifies the labelled data and original selection receipt, takes the winning epoch as the fixed duration, and calls neural.solution.fit_epochs with every labelled row enabled. The validation-based trainer uses the same optimizer loop and evaluates after each yielded epoch. The full fit retains the last update and records loss and coverage per epoch in the separate full-fit/metrics.json. Its identity records all training query IDs by digest and the source of the epoch choice.

submit-full reads the disjoint competition object list, uses its own test feature cache and reloads the full-fit weights by SHA-256. It scores the test objects in official order and writes submission.csv and a checksum receipt in the same full-fit directory. The earlier GTE validation metric describes the earlier split checkpoint. Only external evaluation can measure generalization of the full-data fit.

From the repository root, reproduce both stages in the GTE environment.

```bash
runner=project/experiments/compact-rerankers/run.py
.venvs/gte-ranker/bin/python "$runner" data/project --model gte-base --mode fit-full --device mps
.venvs/gte-ranker/bin/python "$runner" data/project --model gte-base --mode submit-full --device mps
```

The competition file is [full-fit/submission.csv](../../results/gte-base/full-fit/submission.csv). Export verifies the full-fit receipt, data identity and checkpoint digest. The earlier GTE selection report is only needed to train again.

With the saved full-fit weights, run only the second command to regenerate the submission.
