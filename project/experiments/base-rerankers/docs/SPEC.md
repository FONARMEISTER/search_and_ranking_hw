# Larger cross-encoders for VK MARCO

Compare two pretrained rankers of roughly 200–300M parameters with the saved multilingual MiniLM-L12: BAAI/bge-reranker-base and Horizon-Labs/multilingual-reranker-base. Verify the actual sizes from loaded weights. The first is a bilingual ranker on a multilingual XLM-R backbone; the second explicitly targets multilingual retrieval including Russian. Use the existing runner, pinned immutable checkpoints and the same 96-token preprocessing, train/validation query hashes, 10 listwise epochs, selection by full validation nDCG@10, scoring replay and inference benchmark. Extend model selection without changing previous experiments' default outputs. Save independent fitted heads, metrics, timing and a table with the reference; explain the selection, resource/quality tradeoff and what the experiment can establish. Keep the existing presentation deferred. Test split is reserved for the competition.

## Architecture-specific decision

The published Horizon configuration uses masked mean pooling over all final token states. Preserve this pooling and train its native prediction head on the pooled vector. Its fitted parameter budget therefore differs from that of the CLS-based BGE and L12 models. Use the original Transformers 5.17.0 implementation for Horizon and record that runtime difference in the speed comparison.

## Scope change

The user requested a replacement for Horizon with documented Russian-language ranking supervision. Stop the Horizon run and exclude it from the comparison. Select an independently trained checkpoint of the requested scale and check the training sources, scoring implementation and pretrained logit parity before the full fit.

The replacement is Alibaba-NLP/gte-multilingual-reranker-base (306M). Use its native Transformers 5.23.0 implementation and fit its final gated feedforward block and classifier from the post-attention CLS boundary, analogous to BGE and L12. Sections B.2 and B.4 of the mGTE paper document multilingual supervision including corpora with Russian training splits.

GTE finished ahead of L12 on validation. Prepare a separate Kaggle-format candidate from its selected checkpoint and inspect the paired per-query quality difference. The test set is used solely to generate the competition scores after selection.
