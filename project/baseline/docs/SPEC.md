# VK MARCO project specification

Deliver a reproducible ranker, trained weights, an ObjectId/Score submission for the final Kaggle competition, a Russian analysis report, and Russian slides following the course plan with original architecture illustrations. Keep assignment materials intact and record setup in the project README.

## Design and verification

- Read the official labelled query/document pairs and test objects. Stream candidate documents from the corpus. Never train on external relevance judgments or identifiers.
- Compare a tuned BM25F baseline with a supervised lexical ranker and a ranker augmented with frozen Russian sentence embeddings. Add within-document passage evidence for long web pages.
- Use deterministic query-disjoint splits for fitting, model selection and held-out comparisons. Report mean nDCG@10, paired differences and uncertainty. Refit the selected configuration on all available training queries.
- Validate row alignment, uniqueness, finite scores and exact sample/test identifier coverage. Verify reproduction with saved weights; report measured resource use and the data split behind every score.
- Include sources, risks, fallback, model architecture, ablations and speaker notes. The deck belongs in the course repository alongside the implementation.
- Use the official final data if accessible. The course permits HW2 for development. Label any HW2-only results, checkpoint and predictions as a pilot; never represent them as a final submission. A Kaggle leaderboard score requires an actual submission, which is outside the request.

## Deviations and clarifications

The local assignment text was moved to ASSIGNMENT.md so the README can document the executable solution. The competition link and availability statement were refreshed from the instructor's repository, and references to presentation duration were removed as requested. The Kaggle data tab supplied the exact test size and tie rule. Training judgments omit ObjectId, so local evaluation averages tied gains. The official CSV preserves every supplied ObjectId. HW2 was used for a pipeline smoke run only.
