"""Score VK MARCO candidate documents using the pinned Yuanbao yes/no head."""

import hashlib
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "tencent/Tencent-Yuanbao-Reranker-v1.5-0.4B"
REV = "2eea5fed9e74a1a80dd58ddb675b30cf270dfadc"
FILES = {
    "config.json": "07da50a8575e8b45d5d24ac5600db06ddb3b5163ec278c659a9557112f68ebbf",
    "tokenizer_config.json": "fc337831bb79bc498955c023e197854c60168437ddeceaf852b90ec847f21587",
    "model.safetensors": "7f62a792d02a41a3346904f5c48e1d40bd5c4cdc4ce7be6fc363b9c1c2cae492",
    "tokenizer.json": "be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506",
}
SYSTEM = (
    "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
    'Note that the answer can only be "yes" or "no".'
)
INSTRUCTION = (
    "Given a web search query, retrieve relevant passages that answer the query"
)
PREFIX = (
    f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n: {INSTRUCTION}\n: "
)
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n\n\n\n\n"
LIMIT = 160


class Ranker:
    def __init__(self, source, device, *, tokenizer_only=False):
        path = (
            Path(source)
            if source
            else Path(
                snapshot_download(MODEL, revision=REV, allow_patterns=list(FILES))
            )
        )
        for name, digest in FILES.items():
            with (path / name).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError(f"Unexpected Yuanbao file: {name}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            path, local_files_only=True, trust_remote_code=False
        )
        self.tokenizer.padding_side = "left"
        self.suffix = self.tokenizer.encode(SUFFIX, add_special_tokens=False)
        self.device = device
        if tokenizer_only:
            return
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                path,
                local_files_only=True,
                trust_remote_code=False,
                torch_dtype=torch.float32 if device == "cpu" else torch.float16,
                attn_implementation="sdpa",
            )
            .eval()
            .to(device)
        )
        self.tokens = [
            self.tokenizer.encode(w, add_special_tokens=False)[0] for w in ("yes", "no")
        ]
        if self.tokens != [9693, 2152]:
            raise ValueError("Unexpected yes/no tokenizer IDs")
        self.head = self.model.get_output_embeddings().weight.detach()[self.tokens]
        self.checked = False

    def encode(self, query, text):
        body = PREFIX + " ".join(query.split()[:32]) + "\n: " + text
        ids = self.tokenizer.encode(
            body,
            add_special_tokens=False,
            truncation=True,
            max_length=LIMIT - len(self.suffix),
        )
        return ids + self.suffix

    @torch.inference_mode()
    def hidden(self, rows):
        batch = self.tokenizer.pad(
            {"input_ids": rows}, padding=True, return_tensors="pt"
        ).to(self.device)
        mask = batch["attention_mask"]
        positions = (mask.long().cumsum(-1) - 1).masked_fill(mask == 0, 0)
        kwargs = dict(**batch, position_ids=positions, use_cache=False)
        hidden = self.model.model(**kwargs).last_hidden_state[:, -1]
        if not self.checked:
            logits = torch.nn.functional.linear(hidden, self.head).float()
            ref = (
                self.model(**kwargs, logits_to_keep=1)
                .logits[:, -1, self.tokens]
                .float()
            )
            torch.testing.assert_close(logits, ref, rtol=0.004, atol=0.035)
            self.checked = True
        return hidden
