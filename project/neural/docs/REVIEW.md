# Review of the MiniLM reranker

The previous CatBoost project is preserved in commit `93661d080801ba646d70c89747ce5b7b9cc`. The reviewed neural experiment uses source revision `1427fd652930e4ba29e8149678df786c240d8825`. [The run manifest](../model/metrics.json) identifies the data, feature schema, selected checkpoint, parent weights and delivered CSV by digest.

## Independent technical reviews

Two independent read-only reviewers, `neural_technical_a` and `neural_technical_b`, inspected the specification, English explanation, implementation and available evidence. Their initial findings covered three reproducibility issues. The following fixes were included in the delivered run.

- Changing neural input preparation could previously leave a checkpoint eligible for replay. The cache key and checkpoint manifest now identify the preprocessing and activation schema, which replay checks.
- Reading the parent manifest twice could associate an inference run with inconsistent parent weights if the manifest changed concurrently. A run now reads it once and checks the corresponding CatBoost digest.
- Independently replacing the CSV and run manifest could leave stale output undetected after an interrupted run. The writer now records the digest of the emitted CSV in the manifest, so the pair can be verified.

Both reviewers returned for a focused read-only recheck. They verified the fixes and checked the saved metrics, identity and ordering of the submission rows, file digests, and the original-versus-tuned comparison on the same control queries. Neither reported a remaining actionable technical finding. Neither independently repeated the full training run.

## Checks run by the implementer

- Exercised the training path on a small input before the full run. During the uncached full encoder pass, compared split and original model logits on the first batch of each shard.
- Ran ten epochs on Apple M4 Pro (PyTorch MPS). Each epoch covered exactly 322,486 pairs from 10,181 fit queries. Of the ten trained states, epoch 9 maximized standalone validation nDCG@10.
- Compared the frozen and tuned models on the same 2,181 control queries in [the ablation](../model/tuning_effect.json). The paired query bootstrap supports a positive local change. The previously reported control set is reused.
- Replayed test scoring from the saved checkpoint and compared the two CSV files byte for byte. Verified all 63,546 IDs against the competition files and checked that every score was finite.
- Exported the presentation, re-imported the PowerPoint, checked its content and native results table, rendered all seven slides, and inspected the resulting pages.

The official competition score requires an evaluation by Kaggle.

## Reader review

The fresh-context reviewer `neural_reader` read the README, report, English code explanation, figure captions, all seven slides and speaker notes. The reviewer inspected the rendered deck, original illustrations and learning curve alongside the assignment, prior baseline, code and saved measurements. Three local clarifications were requested and incorporated.

- The README and report distinguish disk caches, host process RSS and first-run work. On macOS, a separate measured replay took 11.94 seconds with a maximum RSS of 1,500,397,568 bytes. The replay matched the provided CSV exactly. The cold-run and full-training peak memory was not measured.
- The validation curve now uses uniform 0.001 tick spacing, which is exactly representable at the displayed precision.
- Slide 6 names both comparison pairs and displays the gains from neural fine-tuning and from the final blend versus the prior CatBoost. Slide 7 includes measured runtime by stage.

The updated PowerPoint passed package, layout and re-import checks. The implementer inspected the rendered changes. The same reader rechecked the local corrections in the README, report, figure, final slides and notes and reported all three questions resolved.

## Revision adding the CatBoost baseline

The seven-slide deck now introduces the ranking task and the measured CatBoost baseline before presenting MiniLM. Slide 3 reports all four baseline variants on the common holdout. Slide 7 compares the original and fine-tuned MiniLM, CatBoost, and the final blend. Both results tables were checked against the saved measurements and the rendered slides were inspected. The PPTX is 3,732,998 bytes, compared with 3,733,517 bytes previously.

The fresh reader `baseline_deck_reader` checked the deck, notes, rendered pages, illustrations, both experiment reports, their READMEs and technical explanations, course brief, implementation and metrics. The reviewer asked for more precise descriptions of the second page in the example and the exact boundary of the frozen network. The notes on slides 2 and 5 were corrected and the reader confirmed both questions were resolved.
