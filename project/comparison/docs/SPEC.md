# CatBoost baseline and selection of a neural ranker

Keep the common group split (seed 2026), with 11,634 training and 2,909 validation queries. Reserve every official unlabelled object for the competition. Present two stages in seven slides: CatBoost and a comparison of MiniLM-L4, MiniLM-L6 and Tencent Yuanbao v1.5 0.4B. Rank all candidates independently with each model. Do not mix model outputs. Choose the neural winner by full-validation macro nDCG@10 after ten epochs per neural model. Report MRR@10 and P@10 for grades at least two. Prepare separate test scores and the winning competition CSV.

Use verified public model snapshots. MiniLM freezes each encoder up to the final position-wise FFN and fine-tunes the FFN, pooler and classifier on complete candidate lists. Tencent uses its published colon-prefixed prompt and four-newline cue, the final hidden state, and a fitted yes/no relevance readout. For Tencent, sample the highest- and lowest-graded documents within each training query and train the readout for ten epochs. Evaluate on all candidates after each epoch. Preserve the pretrained backbone. Cache frozen representations by model, data order and preprocessing. Verify the selected epoch, query membership, output hashes, and the complete sequence of official object IDs.

## Scope changes

The previous 0.6B experiment was stopped at the user's request. The earlier multilingual L12 fit remains separately accessible as a historical experiment. The three newly specified checkpoints are the candidates for selection. The presentation should include the baseline, scores for all three candidates and the selection decision.

## Inference speed

Benchmark the fitted baseline and all three selected neural candidates, on exactly the same validation queries and in identical candidate order. Measure warm scoring per query, excluding disk I/O, text/feature preparation and model loading; include model forward and transfer of inputs and scores. Synchronize accelerators, run without concurrent training, perform warm-up and multiple timed passes, and record documents per second and median/p95 query latency with hardware and batch policy. Compare all four in the existing deck.
