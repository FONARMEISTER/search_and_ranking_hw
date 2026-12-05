# Reproduce the 30-epoch GTE experiment

From the repository root, use the existing GTE environment with the dependencies in project/experiments/base-rerankers/requirements-gte.txt and the official data in data/project.

```bash
py=.venvs/gte-ranker/bin/python
runner=project/experiments/compact-rerankers/run.py
out=$(mktemp -d)
"$py" "$runner" data/project --model gte-base --device mps --output "$out" --mode train --epochs 30
"$py" "$runner" data/project --model gte-base --device mps --output "$out" --mode replay
"$py" "$runner" data/project --model gte-base --device mps --output "$out" --mode fit-full --selection-report "$out/gte-base/metrics.json"
"$py" "$runner" data/project --model gte-base --device mps --output "$out" --mode submit-full
```

Compare the generated CSV against the published file with `cmp "$out/gte-base/full-fit/submission.csv" project/experiments/gte-30/results/gte-base/full-fit/submission.csv` on the recorded runtime. A successful comparison exits silently.

To export directly from the published full-fit weights, run the following from the repository root. It copies the checkpoint and its receipt to a fresh directory, runs inference once, and checks the resulting CSV against the published SHA-256.

```bash
published=project/experiments/gte-30/results/gte-base/full-fit
export_dir=$(mktemp -d)
mkdir -p "$export_dir/gte-base/full-fit"
cp "$published"/{metrics.json,*.safetensors} "$export_dir/gte-base/full-fit/"
.venvs/gte-ranker/bin/python project/experiments/compact-rerankers/run.py data/project --model gte-base --device mps --output "$export_dir" --mode submit-full
python3 -c 'import hashlib, json, pathlib, sys; csv, receipt = map(pathlib.Path, sys.argv[1:]); digest = hashlib.sha256(csv.read_bytes()).hexdigest(); print(digest); sys.exit(digest != json.loads(receipt.read_text())["sha256"])' "$export_dir/gte-base/full-fit/submission.csv" "$published/submission.json"
```

The train mode passes the requested epoch count to neural.solution.train. Its default remains ten. Each epoch covers complete training query groups, then scores all validation queries. The strict improvement check retains the first highest nDCG@10. Replay reloads the winning weights and verifies the validation score digest on the recorded runtime. fit-full verifies the identity of the explicitly provided selection report and uses its best epoch for a fresh fit from the upstream pretrained checkpoint. Its training receipt records the selection report's SHA-256. submit-full uses the full-fit weights and test objects to write full-fit/submission.csv. As in earlier GTE experiments, only the last feedforward block and relevance head are optimized, using cached activations of the frozen encoder. Full-fit quality requires external evaluation.

On the seed-2026 split (11,634 training and 2,909 validation queries), epoch 19 of 30 produced the highest nDCG@10 (0.63879). The final fit therefore runs for 19 epochs on all 460,030 labelled query–page pairs. The [validation history](../results/gte-base/metrics.json), [full-fit training history](../results/gte-base/full-fit/metrics.json), and [submission receipt](../results/gte-base/full-fit/submission.json) identify the corresponding weights and output.
