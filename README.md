# LLM Routing

This repository contains three related workflows:

1. **Real-model routing POC**: collect responses, judge quality, and run the
   sequential router.
2. **PRISM alignment judging**: score an existing PRISM JSONL dataset with the
   resumable Muse judge.
3. **Neural and synthetic experiments**: compare judged contexts with neural
   predictions and run the standalone synthetic studies.

Run every command below from the repository root unless a section says
otherwise.

## Setup

Use Python 3.10. The working environment used here is the Conda env
`llm_routing`:

```bash
conda activate llm_routing
python -m pip install datasets matplotlib numpy openai pandas scipy tqdm
```

Candidate and judge calls use the Lumen OpenAI-compatible API:

```bash
export LUMEN_API_KEY="your-lumen-api-key"
```

Dataset downloads use Hugging Face (`TIGER-Lab/MMLU-Pro`, and WildChat /
WildBench when those flags are set). Some Hugging Face datasets require
`huggingface-cli login`.

Large JSONL files, embeddings, predictions, and generated plots are local
artifacts. They are not required to read the code, but the neural and PRISM
commands below need those files to already exist on disk, or you must generate
them first.

## Repository layout

```text
src/                         maintained real-model routing code
data/
  prism_alignment_5_models/  PRISM builder, judge, and local JSONL files
  routing_poc/               routing datasets and POC replay artifacts
experiments/
  neural_routing/            neural predictor and routing comparison
  synthetic/                 synthetic runner and notebook
archive/                     superseded root scripts and notebook checkpoints
docs/                        documentation map
```

## Real-model routing POC

The maintained scripts are in [`src/`](./src/). Read
[`src/README.md`](./src/README.md) for the full pipeline.

### Online generate, judge, and route

This is the main entry point. It needs `LUMEN_API_KEY`. The three arguments
are the prompt count `T`, a comma-separated model list, and one positive
compute value per model, in the same order:

```bash
export LUMEN_API_KEY="your-lumen-api-key"
./src/run_routing.sh 100 \
  "nemotron-3-super-120b-a12b,deepseek-v4-flash,qwen3.6-35b-a3b,gemma-4-31b-it,qwen3.8-27b" \
  "120,284,35,30.7,27"
```

Outputs go to `data/routing_poc/`, including `responses.jsonl`,
`routing_dataset.jsonl`, `parsed_quality_vectors.txt`, `summary.csv`, and
`poc_results/`.

### Standalone stages

`build_dataset.py` and `compare_llms.py` require `--models`. Compare also
requires `--compute-values`. Run these from the repository root so relative
parser paths resolve.

```bash
export LUMEN_API_KEY="your-lumen-api-key"

python src/build_dataset.py \
  --models "nemotron-3-super-120b-a12b,deepseek-v4-flash,qwen3.6-35b-a3b,gemma-4-31b-it,qwen3.8-27b" \
  --n-queries 100

python src/parse_dataset.py \
  --input-file data/routing_poc/routing_dataset.jsonl \
  --output-file data/routing_poc/parsed_quality_vectors.txt

python src/compare_llms.py \
  --models "nemotron-3-super-120b-a12b,deepseek-v4-flash,qwen3.6-35b-a3b,gemma-4-31b-it,qwen3.8-27b" \
  --compute-values "120,284,35,30.7,27" \
  --quality-file data/routing_poc/parsed_quality_vectors.txt \
  --output-dir data/routing_poc/poc_results
```

The parser and comparator do not need an API key if the judged dataset already
exists.

### Extend the 11-model dataset

To append 1,000 new MMLU-Pro prompts and 3,000 WildChat prompts onto the
existing `data/routing_poc/big_dataset/` records:

```bash
export LUMEN_API_KEY="your-lumen-api-key"
python src/build_dataset.py \
  --models "beam-1.0,deepseek-v4-flash,deepseek-v4.1-flash,gemma-4-31b-it,glm-5.3,nemotron-3-super-120b-a12b,ornith-1.0-35b,qwen3-coder-next,qwen3.6-35b-a3b,qwen3.8-27b,qwen3.8-flash" \
  --n-mmlu 1000 \
  --n-wildchat 3000 \
  --output-dir data/routing_poc/big_dataset \
  --append-existing
```

This writes a resumable `data/routing_poc/big_dataset/append_plan.jsonl`.
Rerun the same command after an interruption. Existing responses and judgments
are reused.

## PRISM judging

JSONL files under `data/prism_alignment_5_models/` are local. If
`dataset.jsonl` is missing, generate it first:

```bash
python data/prism_alignment_5_models/generate_dataset.py
```

Then judge:

```bash
export LUMEN_API_KEY="your-lumen-api-key"
python data/prism_alignment_5_models/judge_dataset.py
```

The judge reads `data/prism_alignment_5_models/dataset.jsonl` and writes
`dataset_judged.jsonl`. It flushes each completed record and resumes already
judged records when rerun.

## Neural routing experiment

This experiment needs the judged file
`data/routing_poc/big_dataset/routing_dataset.jsonl`. Install the extra
packages, then run from the repository root.

```bash
python -m pip install -r experiments/neural_routing/requirements.txt

python experiments/neural_routing/run_experiment.py \
  --output-dir experiments/neural_routing/results \
  --epochs 150 \
  --hidden-size 256 \
  --hidden-size-2 128 \
  --cv-folds 5 \
  --alpha-scale 0.005 \
  --eta-reference 0.5 \
  --rho-reference 0.15
```

Pass `--output-dir experiments/neural_routing/results`. If you omit it, the
script writes to `src/neural_routing_experiment/results`.

To skip training and reuse cached predictions:

```bash
python experiments/neural_routing/run_experiment.py \
  --output-dir experiments/neural_routing/results \
  --no-train-model \
  --predictions experiments/neural_routing/results/test_predictions.npy
```

Details are in
[`experiments/neural_routing/README.md`](./experiments/neural_routing/README.md).

## Synthetic experiments

These do not use the real-model datasets or an API key.

```bash
python experiments/synthetic/run_experiments.py
```

Results are written to `icml_llm_routing_results/` in the current working
directory, so run that command from the repository root. The notebook is
[`experiments/synthetic/LLM_routing.ipynb`](./experiments/synthetic/LLM_routing.ipynb).

## Documentation

See [`docs/README.md`](./docs/README.md) for the documentation map.
