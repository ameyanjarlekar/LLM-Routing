# LLM Routing

This repository contains three related workflows:

1. **Real-model routing POC**: collect responses, judge quality, and run the
   sequential router.
2. **PRISM alignment judging**: score an existing PRISM JSONL dataset with the
   resumable Muse judge.
3. **Neural and synthetic experiments**: compare judged contexts with neural
   predictions and run the standalone synthetic studies.

## Repository layout

```text
src/                         maintained real-model routing code
data/
  prism_alignment_5_models/  PRISM records and Muse-judge pipeline
  routing_poc/               routing datasets and POC replay artifacts
experiments/
  neural_routing/            neural predictor, embeddings, predictions, plots
  synthetic/                 synthetic runner and notebook
archive/                     superseded root scripts and notebook checkpoints
docs/                        documentation map
```

Large datasets, embeddings, predictions, and generated results are local
artifacts and are ignored by Git where appropriate.

## Real-model routing POC

The maintained scripts are in [`src/`](./src/). Read
[`src/README.md`](./src/README.md) for the full workflow.

Typical commands from the repository root:

```bash
python src/build_dataset.py
python src/parse_dataset.py
python src/compare_llms.py
```

By default, outputs are written to [`data/routing_poc/`](./data/routing_poc/).
The API-backed runner is [`src/run_routing.py`](./src/run_routing.py), with
[`src/run_routing.sh`](./src/run_routing.sh) as its shell wrapper.

To extend the existing 2,000-prompt big dataset to 6,000 prompts, adding
3,000 WildChat prompts and 1,000 MMLU-Pro prompts while preserving existing
records:

```bash
export LUMEN_API_KEY="your-lumen-api-key"
/home/ameya-anjarlekar/LLM_Routing/.venv/bin/python \
  src/build_dataset.py \
  --models "beam-1.0,deepseek-v4-flash,deepseek-v4.1-flash,gemma-4-31b-it,glm-5.3,nemotron-3-super-120b-a12b,ornith-1.0-35b,qwen3-coder-next,qwen3.6-35b-a3b,qwen3.8-27b,qwen3.8-flash" \
  --n-mmlu 1000 \
  --n-wildchat 3000 \
  --output-dir data/routing_poc/big_dataset \
  --append-existing
```

This command generates missing model responses and judges the new responses
with the configured Muse judge. It writes a resumable
`data/routing_poc/big_dataset/append_plan.jsonl`; rerun the same command after
an interruption. Existing responses and judgments are reused.

## PRISM judging

Set the API key and run:

```bash
export LUMEN_API_KEY="your-lumen-api-key"
python data/prism_alignment_5_models/judge_dataset.py
```

The judge reads `data/prism_alignment_5_models/dataset.jsonl` and writes
`dataset_judged.jsonl`. It flushes each completed record and resumes already
judged records when rerun.

## Neural routing experiment

The neural experiment uses the large judged dataset under
`data/routing_poc/big_dataset/`:

```bash
python experiments/neural_routing/run_experiment.py \
  --epochs 150 \
  --hidden-size 256 \
  --hidden-size-2 128 \
  --cv-folds 5 \
  --alpha-scale 0.005 \
  --eta-reference 0.5 \
  --rho-reference 0.15
```

Use `--no-train-model --predictions experiments/neural_routing/results/test_predictions.npy`
to skip training and reuse cached predictions. Detailed output descriptions
are in [`experiments/neural_routing/README.md`](./experiments/neural_routing/README.md).

## Synthetic experiments

The independent synthetic workflow is:

```bash
python experiments/synthetic/run_experiments.py
```

Its notebook is [`experiments/synthetic/LLM_routing.ipynb`](./experiments/synthetic/LLM_routing.ipynb).

## Documentation

See [`docs/README.md`](./docs/README.md) for the documentation map.
