# Neural-context routing: experiment guide

This guide explains what the runner does, which command answers which
experiment question, how to read its outputs, and how it relates to the
paper's routing algorithm and experiments.
The command-line pipeline, split, and predictor are in
[`run_experiment.py`](./run_experiment.py); policy replays and study plots are
in [`empirical_studies.py`](./empirical_studies.py).

## Start here: choose an experiment

Run commands from the repository root. The standard command below trains the
neural predictor and runs the paper-inspired policy comparisons, ablations, and
horizon studies on both judged and neural-predicted contexts:

```powershell
python experiments/neural_routing/run_experiment.py `
  --dataset data/routing_poc/big_dataset/routing_dataset.jsonl `
  --models "deepseek-v4-flash,nemotron-3-super-120b-a12b,ornith-1.0-35b,qwen3.6-35b-a3b,qwen3.8-flash" `
  --output-dir experiments/neural_routing/results_neural_default
```

The five-model list matches the no-Gemma runs in this repository. Use a
different list only when every selected model has judged records in the input.
The dataset must also provide an estimated compute value for every selected
model. The CLI defaults to `rho_multiplier=1.0` and
`eta_multiplier=0.5`; see
[the parameter discussion below](#defaults-and-theory-sensitive-parameters)
before interpreting finite-horizon results.

| Goal | Add to the standard command | What it answers |
| --- | --- | --- |
| Select the training epoch by cross-validation | `--no-last-epoch` | Does selecting the epoch by five-fold training-only CV change the predictor and downstream results? |
| Compare the one `StreamingRouter` on judged vs predicted contexts | `--no-paper-studies` | How much does replacing judged features with predicted features change routing with the existing router? |
| Evaluate only neural-predicted contexts in the policy and horizon studies | `--neural-predicted-only` | What do the policy comparisons show when only predicted contexts are evaluated? Judged contexts still generate shared feedback. |
| Run only finite-horizon studies | `--horizon-only` | How do cost and satisfaction evolve for horizons 100, 200, 500, 750, and 1,000? |
| Run the five-user personalization study | `--multi-user-only` | Does a separate learner per user outperform one pooled learner? This mode always compares both context sources. |
| Reuse saved predictions | `--no-train-model --predictions PATH` | Can the routing studies be rerun without loading the encoder or retraining? |

`--horizon-only` and `--multi-user-only` are mutually exclusive. The
`--neural-predicted-only` option filters the standard and horizon policy
studies; the five-user study always evaluates both context sources. Use a new
output directory for each run because files in an existing directory can be
overwritten.

## What this experiment is testing

The neural experiment separates two questions:

1. **Feature prediction:** can a model predict the judged quality features
   from the prompt and model identity?
2. **Routing impact:** when the router receives those predicted features
   instead of judged features, how do satisfaction, normalized cost, model
   usage, and constraint performance change?

The neural model is not the routing policy. It supplies a candidate context
vector to the existing online routing code in
[`src/compare_llms.py`](../../src/compare_llms.py). The study reuses one
seeded reward matrix for judged and predicted contexts, so the comparison
isolates the context source rather than changing the reward draws.

### Relationship to the paper and limits of the claim

The research reference is Anjarlekar, Etesami, and Srikant,
[*Chance-Constrained Personalized LLM Routing with Online Preference
Learning*](https://arxiv.org/abs/2610.22695) (arXiv:2610.22695v1, 2026;
[DOI 10.48550/arXiv.2610.22695](https://doi.org/10.48550/arXiv.2610.22695)).
The paper's Section 3 formulation and Algorithm 1 / Eqs. 19–21 provide the
closest correspondence:

- Minimize cumulative known action cost subject to
  `P((1/T) * sum_t Y_t >= 1 - epsilon) >= 1 - delta`.
- Model satisfaction with a logistic generalized linear model and learn from
  only the selected action's Bernoulli feedback.
- Use an optimistic satisfaction estimate, select by minimizing
  `c - lambda * UCB`, and update the satisfaction-deficit queue:
  `lambda <- max(0, lambda + eta * (1 - epsilon + rho - Y))`.

The queue, step-size, and confidence-radius code is in
[`src/compare_llms.py`](../../src/compare_llms.py). The controlled synthetic
counterpart is documented in
[`experiments/synthetic/README.md`](../synthetic/README.md).

This is a conceptual mapping, not an exact reproduction. Theorem 5.4 assumes
boundedness and a known fallback action with satisfaction probability
`nu > 1 - epsilon`, and its guarantees hold for sufficiently large horizons
under the stated assumptions. Neither the paper-inspired neural studies nor
the real-model `StreamingRouter` includes a fallback, so that theorem does
not guarantee their results. The synthetic suite has a perfect fallback but
uses its own environment and protocol.

The paper's Section 6 comparison baselines are SLARouter-style global
constrained routing, BaRP-style unconstrained personalized routing, and an
expectation-constrained primal-dual method. Similarly named repository
baselines are local proxies, not faithful reimplementations. The paper's
cost-regret benchmark is a stationary randomized contextual oracle subject
to the chance constraint. The neural horizon study instead uses a stationary
model-only oracle satisfying an expected-satisfaction constraint.

The neural predictor is an extension beyond the paper's core method. Its
Section 6.3 real-LLM case study uses 100 WildBench v2 queries, five models,
six judged features (including conciseness), and a fixed logistic preference
vector to **simulate** Bernoulli satisfaction. This repository uses its local
judged dataset and six context features including instruction-following
instead of conciseness. The paper-inspired studies generate and share
simulated Bernoulli rewards; they do **not** use the dataset's recorded `Y`
as reward and are not live API success measurements. The direct streaming
POC is a different path and uses the selected action's recorded
judge-threshold `Y`. Neural-experiment compute values are proxies, not
measured production costs.

| Paper section | Repository entry point | Important difference |
| --- | --- | --- |
| 6.1, routing comparisons | Default `--paper-studies` | Baselines are repository proxies; outcomes are simulated from the judged contexts. |
| 6.2, ablation | Default `--paper-studies` | Ablation settings are repository-specific (including `epsilon=0.30`). |
| 6.3, real-LLM case study | No exact counterpart; neural feature-prediction study | Local dataset/features and predicted contexts differ from the paper's 100-query WildBench v2 setup. |
| 6.4, personalization | `--multi-user-only` | Five simulated users here, versus three users sharing a request sequence in the paper. |
| 6.5, horizon scaling | `--horizon-only` | Horizons and oracle differ; here the oracle is model-only and expected-satisfaction constrained. |

## Data and prompt split

The default input is
[`data/routing_poc/big_dataset/routing_dataset.jsonl`](../../data/routing_poc/big_dataset/routing_dataset.jsonl).
The runner reads one judged record per selected prompt/model pair. The split
population contains only prompt IDs that have a record for every selected
model, so every held-out prompt offers the same action set.

Defaults are:

| Setting | Default |
| --- | --- |
| Dataset | `data/routing_poc/big_dataset/routing_dataset.jsonl` |
| Output directory | `src/neural_routing_experiment/results` |
| Selected models | `deepseek-v4-flash`, `gemma-4-31b-it`, `nemotron-3-super-120b-a12b`, `ornith-1.0-35b`, `qwen3.6-35b-a3b`, `qwen3.8-flash` |
| Test prompts | 1,000 |
| Validation prompts | 1,000 |
| Random seed | 20241103 |
| Cleaning | Off; empty responses and all-zero metrics are retained |

For 6,000 complete prompts and the five-model example above, the random
prompt-level split is 4,000 train / 1,000 validation / 1,000 test. The split
is seeded, disjoint, and saved in `data_split.json`. Only training prompts
are used for fitting or cross-validation; test prompts are held out for final
feature and routing evaluation.

Cleaning is off by default to retain failed response pairs for the
zero-context policy studies. Use `--cleaning` to remove empty responses,
invalid judge values or quality vectors, and all-zero judge records. Paper
studies require cleaning to remain off, so `--cleaning` cannot be combined
with the default paper studies; use `--no-paper-studies` as well if you
deliberately want the cleaned direct-router comparison.

Even without cleaning, rows still need the structural data used by the
experiment: a prompt ID and question, model ID, seven numeric `judge_metrics`,
a six-value `quality_vector`, and binary `Y`. Duplicate prompt/model pairs
are rejected. The six router features and seven training targets are read from
`judge_metrics`; `quality_vector` is checked as a required dataset field.
The record's binary `Y` is not the generated routing reward. When paper
studies prepare held-out contexts, an empty response or all-zero judge record
is represented by a zero six-dimensional context. Its generated reward
probability is `sigmoid(0) = 0.5`.

Disabling cleaning does not repair malformed values. Numeric fields still
need to be finite and in the expected range; malformed records can fail
during feature preparation or routing instead of being filtered.

## Predictor implementation

The model predicts judged metrics; it does not read the model's answer text.
For each record:

1. Encode the prompt question with the normalized
   `sentence-transformers/all-MiniLM-L6-v2` embedding.
2. Append a one-hot vector identifying the candidate model.
3. Predict the seven judge metrics with a feed-forward MLP and sigmoid output.

The output order is correctness, relevance, completeness, clarity,
instruction-following, safety, and satisfaction. The first six predictions
form the router context; the predicted satisfaction is evaluated as a target
but is not part of the routing context.

This is not the paper's six-feature vector: the paper uses correctness,
relevance, completeness, clarity, conciseness, and safety. The seven-target
predictor and predicted-context comparison are repository-specific additions.

The default MLP has two hidden layers (128 and 64 units), ReLU activations,
0.1 dropout per hidden layer, and seven sigmoid outputs. It is trained with
mean squared error and AdamW (learning rate `0.001`, weight decay `0.0001`,
batch size `128`) for 100 epochs by default. Prompt embeddings are cached in
`prompt_embeddings.npy`. The embedding cache is currently reused based on row
count alone; use a fresh output directory when changing the dataset, record
order, or encoder, or cached vectors may be paired with the wrong records.

The configured compute estimates for the default six models are
`70, 31, 120, 35, 35, and 27`, respectively, in the order listed above. They
are divided by the largest selected value before routing. These values are
explicit estimates in `run_experiment.py`, not measured costs.

### Epoch selection

- **Default, `--last-epoch`:** train on all training prompts for 100 epochs
  and use the final epoch. The separate validation set is monitored but does
  not choose the checkpoint.
- **`--no-last-epoch`:** run five-fold CV within the training prompts, choose
  the median best epoch across folds, then train the final model on all
  training prompts. The separate validation set remains untouched by
  selection.
- **`--train-without-validation`:** train for the requested epochs without a
  validation split. Because the default validation count is 1,000, pass
  `--validation-prompts 0` with this mode.

Keep `--epochs` positive. The current CLI accepts zero, which skips optimizer
updates and leaves the predictor randomly initialized.

## Policy and reward implementation

All routing contexts use six judge-quality features normalized by
`sqrt(6)`. Per-model compute estimates are divided by the maximum selected
compute value, giving normalized costs. The true and predicted runs share
those costs.

For the standard and horizon paper-inspired studies, the runner creates one
reward probability for each held-out prompt/model pair:

```text
p(t, model) = sigmoid(theta_star.T @ judged_context(t, model))
Y(t, model) ~ Bernoulli(p(t, model))
```

`theta_star` is the router's unit-norm vector multiplied by
`--theta-scale` (default `3`). The same generated binary reward matrix is
reused for each method and for the judged-vs-predicted context comparison.
The five-user study draws a separate preference vector and reward matrix per
simulated user, then reuses each user's rewards across the two context
sources.

`--paper-studies` is enabled by default. It compares four policies on
`epsilon = 0.20, 0.23, 0.26, 0.29, 0.32`, and runs three ablations at
`epsilon = 0.30`, plus the finite-horizon study:

| Policy or ablation | Implementation in this runner |
| --- | --- |
| Ours | Contextual logistic-MLE UCB with the dual queue and `rho` safety margin |
| Global constrained | Per-model empirical success estimates with a Hoeffding-style UCB and a dual queue; not contextual |
| Unconstrained contextual | Contextual UCB without the satisfaction queue |
| Expectation-constrained primal-dual | Contextual UCB and queue with target `1 - epsilon`, without `rho` |
| No-Queue | Ours' contextual UCB without queue updates |
| No-Rho | Ours with the queue target reduced to `1 - epsilon` |

The paper-study learner recomputes a regularized logistic MLE from selected
actions. The `StreamingRouter` used by the direct comparison instead uses the
linear estimate in `src/compare_llms.py`; the two paths should not be treated
as identical estimators. Summary confidence intervals are normal-approximation
95% intervals over the randomized replay trials.

### Horizon and personalization questions

- **Horizon (`--horizon-only`):** at `epsilon=0.20`, use horizons 100, 200,
  500, 750, and 1,000. Each trial takes nested prefixes of a seeded
  permutation of the same held-out prompts, so all methods share the same
  examples and rewards. Cost regret is measured against a stationary
  model-only oracle that meets the expected-satisfaction target on the full
  held-out population. This requires at least 1,000 test prompts.
- **Five-user (`--multi-user-only`):** each of five simulated users routes
  all held-out prompts (1,000 by default). A personalized learner keeps separate
  parameters per user; the pooled learner shares one model across users.
  Outcomes are generated using each user's own preference vector. This mode
  always writes results for both judged and predicted contexts. The current
  configuration metadata describes 1,000 prompts, so keep the default test
  size when using this mode.

The horizon oracle and the direct-router per-prompt oracle use different
definitions. Do not compare their regret values as if they were the same
metric; each run's configuration file records its definition.

These protocols differ from the paper's Section 6.4 personalization study
(three users sharing the same request sequence) and Section 6.5 horizon study
(`T` in `{100, 250, 500, 1000, 2000}`). Results are repository experiments,
not reproductions of those paper figures.

## Defaults and theory-sensitive parameters

Other relevant defaults are 100 randomized replays per study setting,
`eta_multiplier=0.5`, `rho_multiplier=1.0`, `alpha_scale=0.005`, and
`alpha_scale_multiplier=1.0`. The router uses `epsilon=0.20`, `delta=0.05`,
`nu=0.9`, and `beta=1.0` in its direct default configuration. The study
epsilon/horizon sweeps listed above override epsilon for each setting. The
code computes `eta = eta_multiplier * C_eta / sqrt(T)` and
`rho = rho_multiplier * C_rho / sqrt(T)`; the paper specifies these
`1/sqrt(T)` forms in Eq. 21. The formula implementations are in
[`src/compare_llms.py`](../../src/compare_llms.py).

The neural CLI's default `eta_multiplier=0.5` halves the paper's specified
step size, while `rho_multiplier=1.0` retains the paper's `rho` formula. At
`delta=0.05` and `T=1,000`, that formula gives `rho` about `0.468`; for the
study epsilon values, `1 - epsilon + rho > 1`, so even a successful binary
reward increases the queue. At `T=100`, `rho` is about `1.48`. This describes
finite-horizon queue arithmetic; it is not by itself evidence that the `rho`
formula was implemented incorrectly. The paper's theorem is for sufficiently
large horizons and assumes a reliable fallback, which these neural studies do
not have.

The paper also uses `rho_max*` in its finite-horizon chance-constraint
discussion (Lemma 3.6); that quantity is a maximum expectation margin and is
not the same object as the algorithm's Eq. 21 queue parameter `rho`.
`--rho-multiplier 0.03` is an optional sensitivity variant, not the paper's
specified margin or a theorem certification. The `nu=0.9` value enters the
step-size formula here; without an implemented fallback, it does not supply
the paper's fallback assumption.

## Run variants

### Cross-validation-selected epoch

Use a separate output directory; `--no-last-epoch` selects the CV path:

```powershell
python experiments/neural_routing/run_experiment.py `
  --dataset data/routing_poc/big_dataset/routing_dataset.jsonl `
  --models "deepseek-v4-flash,nemotron-3-super-120b-a12b,ornith-1.0-35b,qwen3.6-35b-a3b,qwen3.8-flash" `
  --no-last-epoch `
  --output-dir experiments/neural_routing/results_cv_example
```

### Direct `StreamingRouter` comparison

The direct mode is selected with `--no-paper-studies`. It routes the same
generated reward matrix once with judged contexts and once with predicted
contexts at `epsilon=0.20`, and also runs the epsilon sweep
`0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40`. It writes the
standard POC-compatible trial/plot files and a merged comparison. This mode
does not run the four-policy paper-inspired comparisons or their ablations.

**Known issue:** this mode's epsilon sweep includes `epsilon=0.10`. With the
default `nu=0.9`, the theoretical formula has `xi=1` at that value, but
floating-point rounding currently lets it through and produces an enormous
`eta`. Do not interpret the `epsilon=0.10` result until this boundary is
handled explicitly.

```powershell
python experiments/neural_routing/run_experiment.py `
  --dataset data/routing_poc/big_dataset/routing_dataset.jsonl `
  --models "deepseek-v4-flash,nemotron-3-super-120b-a12b,ornith-1.0-35b,qwen3.6-35b-a3b,qwen3.8-flash" `
  --no-paper-studies `
  --output-dir experiments/neural_routing/results_direct_example
```

The direct mode's satisfaction regret uses a per-prompt hindsight oracle
(highest generated reward, cheapest model on ties). This is not the stationary
constraint-feasible oracle used by the horizon study.

### Reuse a trained predictor

The prediction array must match the test split and selected model order. The
runner checks saved split metadata when it is available:

```powershell
python experiments/neural_routing/run_experiment.py `
  --dataset data/routing_poc/big_dataset/routing_dataset.jsonl `
  --models "deepseek-v4-flash,nemotron-3-super-120b-a12b,ornith-1.0-35b,qwen3.6-35b-a3b,qwen3.8-flash" `
  --no-train-model `
  --predictions experiments/neural_routing/results_neural_default/test_predictions.npy `
  --output-dir experiments/neural_routing/results_cached_example
```

Paper studies still run by default in cached mode. Add `--no-paper-studies`
to run the direct router comparison instead. Reuse predictions only with the
same dataset contents and record order, encoder, selected models, and split
used to create them; the cached-file checks do not fingerprint all of these
inputs.

## Outputs and how to read them

The output directory is specific to one run configuration. A training run
writes:

| File | Meaning |
| --- | --- |
| `data_split.json` | Seed, selected models, and exact train/validation/test prompt IDs |
| `prompt_embeddings.npy` | Cached prompt embeddings in record order |
| `test_predictions.npy` | Seven predicted judge metrics for held-out records |
| `final_training_history.csv`, `training_performance_final.png` | Per-epoch training and validation loss |
| `prediction_metrics.json` | Train, validation, and test MAE/MSE by model |
| `test_prediction_errors.csv` | Test MAE/RMSE by model and each of the six routing features |
| `test_prediction_error_by_metric.png` | Side-by-side MAE/RMSE bars across routing features and models |

When `--no-last-epoch` is used, `cross_validation_history.csv`,
`cross_validation_summary.csv`, and `training_performance_fold1.png` contain
the fold-level epoch-selection results.

Cached mode skips training files and reuses the file supplied through
`--predictions`; it still writes the new split metadata and the files for the
selected routing-study mode.

With the default paper studies, `paper_studies/` contains:

- `algorithm_comparison_trials.csv` and `algorithm_comparison_summary.csv`
- `ablation_trials.csv` and `ablation_summary.csv`
- `horizon_comparison_trials.csv` and `horizon_comparison_summary.csv`
- `empirical_studies_config.json`, including reward seeds, hyperparameters,
  failed-pair handling, confidence intervals, and regret definitions
- Per-context-source plots for satisfaction, cost, constraints, model usage,
  ablations, and horizons

With `--multi-user-only`, the subdirectory instead contains
`multi_user_trials.csv`, `multi_user_summary.csv`, `multi_user_config.json`,
and satisfaction/cost/constraint plots.

With `--no-paper-studies`, the output also includes
`routing_true_judged_steps.csv`, `routing_neural_predicted_steps.csv`,
`epsilon_comparison.csv`, `comparison.json`, and `experiment_config.json`.
POC-compatible case results are written under `actual_judged/` and
`neural_predicted/`; merged plots and CSVs are under
`merged_poc_results_1000/`.

In the current `epsilon_comparison.csv`, `satisfaction_exceeded_rate` is
overwritten with the trial-level constraint probability and duplicates
`constraint_probability`; it is not the per-round rate calculated earlier in
the pipeline. Use `constraint_probability` for the plotted trial-success
metric.

Feature-error plots measure prediction error on held-out judge metrics; they
do not measure routing regret. The paper-study satisfaction/cost plots measure
the simulated reward and estimated normalized costs described above, not
observed API success rates or invoices.

## Installation

Use the repository's `llm_routing` environment and install the experiment
dependencies:

```powershell
python -m pip install -r experiments/neural_routing/requirements.txt
```

The first uncached run downloads
`sentence-transformers/all-MiniLM-L6-v2`. No API key is used by this runner;
it reads the local judged JSONL and simulates the routing rewards.
