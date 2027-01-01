# LLM Routing

This repository contains three related workflows:

1. **Real-model routing POC**: collect responses, judge quality, and run the
   sequential router.
2. **PRISM alignment judging**: score an existing PRISM JSONL dataset with the
   resumable Muse judge.
3. **Neural and synthetic experiments**: compare judged contexts with neural
   predictions and run the standalone synthetic studies.

## Paper and scope

The research reference is Ameya Anjarlekar, Rasoul Etesami, and R. Srikant,
“Chance-Constrained Personalized LLM Routing with Online Preference
Learning,” arXiv:2610.22695v1 (2026),
[https://doi.org/10.48550/arXiv.2610.22695](https://doi.org/10.48550/arXiv.2610.22695).
The paper formulates cost-minimizing online routing under a high-probability
constraint on realized binary satisfaction. Its primal-dual GLM-UCB router
uses optimistic satisfaction estimates and a virtual queue; Theorem 5.4
assumes, among other conditions, a known reliable fallback action and
sufficiently large horizon.

This repository is a research implementation and extension, not a complete
reproduction of the paper's reported experiments or theorem guarantees. The
[neural](./experiments/neural_routing/README.md) and
[synthetic](./experiments/synthetic/README.md) guides map the paper's
algorithm and Section 6 studies to the repository's code and explain the
differences.

Run every command below from the repository root unless a section says
otherwise.

Shell examples marked `bash` use Bash or Git Bash. In PowerShell, set the API
key with `$env:LUMEN_API_KEY = "your-lumen-api-key"`; the neural-routing
examples use PowerShell syntax.

## Setup

Use Python 3.10. The working environment used here is the Conda env
`llm_routing`:

```bash
conda activate llm_routing
python -m pip install datasets matplotlib numpy openai pandas scipy tqdm
```

The tracked dataset JSONL files use Git LFS. Install Git LFS before cloning
and run `git lfs pull` if the files are not materialized in your checkout.

Candidate and judge calls use the Lumen OpenAI-compatible API:

```bash
export LUMEN_API_KEY="your-lumen-api-key"
```

Dataset downloads use Hugging Face (`TIGER-Lab/MMLU-Pro`, and WildChat /
WildBench when those flags are set). Some Hugging Face datasets require
`huggingface-cli login`.

Several JSONL dataset snapshots under `data/` are tracked by Git. Generated
responses, embeddings, predictions, plots, and other run outputs may be local
artifacts. The commands below use the tracked dataset paths where available;
see each data guide for what must be generated locally.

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

**Research caveat:** at the documented finite horizons, the paper's Eq. 21
`rho` formula can make the queue rise even on successful outcomes. This is a
finite-horizon consequence of the specified margin, not by itself evidence
of a formula mismatch. More importantly, the real-model `StreamingRouter`
does not include the reliable fallback required by the paper's theorem, so
its POC plots do not establish that theorem's constraint guarantee. The
retrospective epsilon sweep also has a numerically singular setting at
`epsilon=0.10`. See [`src/README.md`](./src/README.md).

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
`poc_results/`. This command can make up to `T × number-of-models` candidate
calls and corresponding judge calls; check provider access and costs before
running it.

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
are reused. At the requested size this can involve up to 44,000 candidate
calls and a similar number of judge calls; verify the API budget and dataset
terms before starting.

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

This experiment asks whether a neural model can replace the judged quality
features used as context by the online router. It needs the local judged file
`data/routing_poc/big_dataset/routing_dataset.jsonl`; it does not call an LLM
API. Install the experiment dependencies and run from the repository root:

```bash
python -m pip install -r experiments/neural_routing/requirements.txt

python experiments/neural_routing/run_experiment.py \
  --dataset data/routing_poc/big_dataset/routing_dataset.jsonl \
  --models "deepseek-v4-flash,nemotron-3-super-120b-a12b,ornith-1.0-35b,qwen3.6-35b-a3b,qwen3.8-flash" \
  --output-dir experiments/neural_routing/results_neural_example
```

The default split is 4,000 train / 1,000 validation / 1,000 test prompts when
6,000 complete prompts are available. The predictor trains for 100 epochs and
uses its final epoch by default; policy comparisons, ablations, and
finite-horizon studies also run by default on judged and neural-predicted
contexts. Use
`--no-last-epoch` for cross-validation-based epoch selection, or
`--no-paper-studies` for the direct judged-vs-predicted `StreamingRouter`
comparison. The default output location, if `--output-dir` is omitted, is
`src/neural_routing_experiment/results`.

The CLI default `rho_multiplier=1.0` uses the paper's Eq. 21 safety-margin
formula. At `T=1,000`, `rho` is about `0.468`, so `1 - epsilon + rho` exceeds
the maximum binary reward for the study's epsilon values and the queue rises
even on success. This finite-horizon behavior and the missing fallback mean
these runs are not a validation of the paper's theorem. Setting
`--rho-multiplier 0.03` is a separate sensitivity variant; it is not the
paper's prescribed setting or a theorem certification.

To skip training and reuse cached predictions:

```bash
python experiments/neural_routing/run_experiment.py \
  --dataset data/routing_poc/big_dataset/routing_dataset.jsonl \
  --models "deepseek-v4-flash,nemotron-3-super-120b-a12b,ornith-1.0-35b,qwen3.6-35b-a3b,qwen3.8-flash" \
  --output-dir experiments/neural_routing/results_cached_example \
  --no-train-model \
  --predictions experiments/neural_routing/results_neural_example/test_predictions.npy
```

The paper-style studies generate simulated Bernoulli rewards from judged
contexts; their satisfaction values are not live API success rates. See the
[neural experiment guide](./experiments/neural_routing/README.md) for the
method, defaults, paper correspondence, run choices, and output files.

## Synthetic experiments

The synthetic suite is a separate controlled benchmark for policy behavior
and theory-motivated ablations. It does not use the real-model dataset or an
API key.

```bash
python experiments/synthetic/run_experiments.py
```

Results are written to `icml_llm_routing_results/` in the current working
directory, so run that command from the repository root. The notebook is
[`experiments/synthetic/LLM_routing.ipynb`](./experiments/synthetic/LLM_routing.ipynb).
See the [synthetic experiment guide](./experiments/synthetic/README.md) for
the nine study questions, assumptions, and output map.

## Documentation

See [`docs/README.md`](./docs/README.md) for the documentation map.

## Before redistribution

This checkout does not currently include a `LICENSE` file. Do not assume
that the code or included data are licensed for reuse. Before publishing or
redistributing data, check the terms and attribution requirements of the
upstream datasets and API providers; the repository includes dataset
snapshots and generated model/judge records. Cite the paper above when
describing the research context, but do not imply that repository results
reproduce its reported results.
Before staging a public release, inspect `git status` and exclude local result
directories, private prompts, API responses, and credentials unless their
release is explicitly intended and permitted. Archived scripts and notebook
checkpoints should also be reviewed for machine-specific paths and saved
outputs; the archive is historical, not a supported workflow.
