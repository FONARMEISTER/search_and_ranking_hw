# Checkpoint provenance

The MiniLM-L4 and MiniLM-L6 task checkpoints include the fitted final FFN, pooler and scalar classification head, initialized from the corresponding Sentence Transformers MS MARCO model and fine-tuned on VK MARCO. Their upstream model cards identify Apache License 2.0. [L4 revision](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L4-v2/tree/777b2f369bc1c2f850df8bd367ed1654bda4497b) · [L6 revision](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a)

The Tencent artifact contains our trained offset to the yes/no readout. Its base model is downloaded separately. The original Tencent license is included here. [Tencent revision](https://huggingface.co/tencent/Tencent-Yuanbao-Reranker-v1.5-0.4B/tree/2eea5fed9e74a1a80dd58ddb675b30cf270dfadc)
