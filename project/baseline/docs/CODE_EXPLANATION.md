# How the VK MARCO ranker works

## Entry point and data contract

Run `project/baseline/solution.py` from the course checkout with the extracted competition directory. It reads the two query files, four-column training judgments, a TSV corpus and the test objects. When a sample submission is present, it checks that the sample contains exactly the same object IDs. The project reuses the HW2 readers, Russian Snowball tokenizer and tie-aware metric from `homeworks/hw2-text-ranking/solution.py`. Keep that file in its repository location.

`load` orders labelled pairs by query and document ID so CatBoost groups are contiguous. The test rows follow in their original order. Training uses the grades 0–3. The models see no IDs, input row positions, domain identities or external relevance labels.

## From pages to features

`features.extract` builds an inverted mapping from candidate document IDs to matrix rows. It scans the corpus twice, decoding only selected pages. The first pass collects document frequencies for query terms and mean title/body lengths across the union of **unlabelled candidate texts** from all splits. This is a transductive collection statistic, including at scoring time. Both passes truncate page bodies at 24,000 Unicode characters. Text uses lowercase tokens of at least two characters and Russian Snowball stems.

`lexical` constructs four BM25F scores. It combines title and body frequencies after length normalization (`b_title=.3`, `b_body=.6`, body weight 1), then applies saturation once per distinct query term. The grid crosses two `k1` values (0.8, 2.0) with two title weights (2, 8). IDF is `log(1 + (N - df + 0.5)/(df + 0.5))`. The 19 lexical features include these four scores, field coverage, phrase/bigram matches, frequency, length, URL structure and the position of the first matching body token.

Three more features use 64-token body windows starting every 32 tokens. Coverage is the share of the query's total IDF covered by distinct matched terms. For each window, density is coverage times `log1p(number of query-token hits)`. The features are maximum coverage, maximum density and coverage in the first window. Empty fields receive zero overlap.

`TitleEncoder` uses the pinned open `cointegrated/rubert-tiny2` checkpoint in evaluation mode on CPU. It truncates requests and titles to 48 model tokens, encodes them separately with the same weights and normalizes their CLS vectors. A dot product gives the 23rd feature. The encoder has no training step here. Title embeddings are discarded after filling the candidate rows for a small batch.

## Fitting and selection

`split_queries` sorts query IDs by a seeded SHA-256 digest and assigns disjoint fit, selection and holdout sets. `experiment` fits three CatBoostRanker models on the same fit queries with fixed YetiRank settings (350 trees, depth 6, learning rate 0.055). The nested feature sets contain 19, 22 and 23 inputs. The lexical baseline picks its best of four formulas on the selection set. The production variant is the highest-scoring of the four systems on that same set. The independent holdout contributes no selection decision.

`per_query` computes nDCG@10 with gain `2**grade - 1` and averages over queries, assigning zero to a query with zero ideal gain. Kaggle breaks tied scores by ascending ObjectId. Training judgments have no ObjectId, so local evaluation averages the gain within tied score blocks. The report's paired percentile interval resamples whole holdout queries with replacement 3,000 times. It applies to the mean difference against the local BM25F baseline with fixed fitted models.

`experiment` refits the selected learned variant on all labelled queries. `solution.py` saves its CatBoost weights, selection metadata, measurements and one finite score for each original test ObjectId. A selected BM25F baseline requires only its formula index. The CSV is published by replacing a temporary file after all rows have been written.

## Reproduction and limits

`--cache-dir` caches a float32 feature matrix and document count under a digest of data, feature code, the shared HW2 implementation and the pinned encoder revision. A custom local encoder path also contributes its checkpoint and tokenizer file hashes. `--model-dir` replays the checkpoint with the same fingerprint. This is a competition-batch replay contract. A new collection changes IDFs and triggers a new fit. Reuse the pinned dependencies and thread setting in the README. Resource readings include the Python process and are platform-specific.

The evaluation measures reranking within the supplied candidates. It cannot measure retrieval of a document absent from those candidates. The neural feature sees only the title, and the body cap can hide an answer near the end of a long page. The official leaderboard uses held-back test labels.

## Analysis artifacts

`analyze.py` opens the matching feature cache and trains the selected variant again on the original fit subset. It checks both mean holdout values against `model/metrics.json` before using its predictions. This avoids evaluating all-data checkpoint weights on training examples. It groups complete holdout queries by token count, examines a preselected spelling variation (QueryId 25860), and writes grade, title, first-ranked document and nDCG to `model/analysis.json`. Its plot shows paired holdout differences and bootstrap intervals rather than absolute leaderboard scores. The measured report and the slides refer to these two JSON files. The sources and prompts for the generated illustrations are listed in [figures/README.md](../figures/README.md).

## Checkpoint and cache integrity

Each cache filename includes a separate SHA-256 digest of the ordered query/document rows. Weights are published under their content hash and verified on load. The JSON manifest is replaced atomically once the completed run has published its weights and metrics. The analysis program compares the checkpoint information in the metrics with that manifest. A concurrent reader rejects a mismatched report rather than silently combining results from different runs. The measured cold run used four threads for embedding and model fitting. Current code also sets that limit when building a CatBoost Pool and predicting.
