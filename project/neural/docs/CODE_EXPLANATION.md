# How the fine-tuned ranker works

## Inputs and document text

The entry point is `project/neural/solution.py`. It reuses the parent project's readers, query-disjoint split, gain and tie rules. A row is a labelled query/document pair or a test object from the supplied competition list. The four-character prefixes in `prepare.passage` are lexical matching keys. The function scans windows of 48 words with a stride of 24, ordering windows by the number of distinct matched query prefixes, then the total number of matches. Ties keep the earliest window. It returns the original words of the chosen window. The source body is capped at 24,000 characters by the baseline corpus reader.

The tokenizer receives the query (first 20 words, capped at 180 characters) and a document string (first 18 title words plus the selected window). Both streams share a 96-subword budget including special tokens. The model jointly contextualizes their tokens. This differs from the baseline's independent query and title embeddings. `prepare.py` pins the public mMARCO revision; the optional offline mirror must match the six pinned file hashes.

## What changes during fine-tuning

The source is a pretrained 12-layer multilingual MiniLM cross-encoder for text ranking. All layers through the final self-attention output are frozen in evaluation mode. The position-wise final feed-forward sublayer, its residual and normalization, and the original classification head are kept. Their 1,330,561 parameters are trainable. The scoring head reads only CLS. Consequently, computing the final position-wise sublayer on the CLS vector gives the same output as evaluating it on the sequence and then taking CLS. A check compares both outputs on the first batch of each newly computed shard.

`prepare` caches post-attention CLS vectors in fp16 shards. GPU execution uses half precision for the frozen network, and optimization uses a fresh fp32 copy of the trainable layers. The cache key covers the corpus, pair order, pinned model revision, input/activation schema and device. An incomplete shard never replaces the final file. A clean run scans the corpus for tokenization, evaluates the frozen network once per candidate pair, and can reuse those vectors for all epochs.

## Training, selection and prediction

Each epoch visits every fit query in seeded random order. A batch includes up to 32 complete queries. The target distribution within each query is proportional to exponential gain (2 raised to the grade, minus one). The loss is cross-entropy against the document softmax, averaged over queries. Padded positions are masked. The program checks the number of pairs seen every epoch. AdamW uses a learning rate of 0.00002, weight decay of 0.01 and gradient norm clipping at one.

A zero-shot validation measurement precedes ten training epochs. After each epoch `scores` switches to evaluation mode and `baseline.per_query` calculates mean validation nDCG@10. The checkpoint uses the highest standalone validation nDCG@10 across the ten trained epochs, with the earliest epoch winning ties. Its trainable state is saved in safetensors. The validation and control queries never enter this optimization.

The parent CatBoost ranker is fitted on fit queries for honest validation/control predictions. For test predictions we reuse the previous all-training-query checkpoint. `standardized` centers and scales each model's scores separately within each query. The neural weight is chosen from 0, 0.1, …, 1 using validation scores after checkpoint selection. The control comparison uses a fixed checkpoint and weight. A percentile interval resamples control queries, pairing both systems' nDCG@10 values within query. This control set was previously used to report the original system, so it is a repeated benchmark.

For replay, `--replay` verifies the data and checkpoint digests, loads the saved head and selected blend weight, computes test scores and atomically writes the CSV in the original object order. For an empty or weak title, body evidence can still contribute. The short input budget and the prefix-based passage choice can miss paraphrases or answers outside the selected window. The model cannot retrieve pages outside the supplied candidate lists.

The run metadata binds the selected head to the preprocessing schema, parent CatBoost weight hash and CSV SHA-256. A single baseline manifest supplies both the checksum and the weights for a run. Replaying a checkpoint with another schema or another parent ranker raises an error. When verifying the delivered CSV, compare its checksum with the one recorded in the metrics.

The separate compare.py command holds the text inputs, candidate set and query split fixed, evaluates the original and selected heads on the same control queries, and records the standalone fine-tuning effect with a paired bootstrap interval. These diagnostics do not influence checkpoint or blend selection.

## CLI and cached replay

With only the competition data path and `--submission_file`, the entry point loads the shipped checkpoint. It selects CUDA, MPS or CPU according to availability. Cache directories default to the repository's ignored `data/` directory. A verified mirror in `data/mmarco-base` takes precedence over the pinned Hugging Face model unless the caller supplies `--source`. Use `--train` for a new ten-epoch run. Existing training commands with an explicit output directory and no mode flag still train. Passing `--replay` explicitly allows loading a checkpoint from any output directory.

Both rankers call `baseline.feature_matrix` to validate the full matrix dimensions and finite values and to cache the matrix together with the document count. A new cache is written to a temporary file before publication. In `--strict-replay` mode `write_csv` checks the digest of the candidate CSV against the selected run before replacing the output. This option is intended for byte-level comparison in the original environment. Different devices can produce slightly different scores.
