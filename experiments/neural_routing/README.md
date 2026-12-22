# Neural routing experiment

This experiment compares two ways to provide contexts to the existing
`StreamingRouter` in `src/compare_llms.py`:

1. **Judged vectors:** use the six-dimensional `quality_vector` already
   produced by the Muse judge.
2. **Neural vectors:** encode each prompt with
   `sentence-transformers/all-MiniLM-L6-v2`, append a one-hot model ID, and
   predict all seven Muse metrics with a small PyTorch MLP. The predicted first
   six metrics become the router context.

   The model answer is not a neural-network input; it is retained only for
   judging and evaluation.

   The default predictor is a two-hidden-layer MLP:
   `input -> 128 -> 64 -> 7`, with ReLU activations, 0.1 dropout after
   each hidden layer, and AdamW weight decay of `0.0001`.

Both approaches use the same counterfactual outcome environment. For each
prompt/model, the judged six-dimensional quality vector is normalized to
`true_x`, then

```text
p = sigmoid(THETA_STAR.T @ true_x)
Y ~ Bernoulli(p)
```

with `5 * THETA_STAR`, where `THETA_STAR` is the existing unit-norm vector
from `src/compare_llms.py`. The scale defaults to 5 and can be changed with
`--theta-scale` (for example, `--theta-scale 1`). The resulting theta has norm
equal to the selected scale. The
outcome matrix is sampled once with a fixed seed and reused by both routers,
so the comparison measures the effect of predicted contexts rather than
different random feedback. Satisfaction is the realized `Y` of the selected
model at each round. This isolates the effect of replacing the context with a
neural prediction; it does not pretend the predicted score is the feedback
observed from a model.

At every routing timestep `t`, the router receives one `X_t` matrix with one
six-dimensional vector per candidate model. It selects one model, observes only
that model's `Y_t`, and then updates `V`, `b`, `theta_hat`, and `lambda`. The
`routing_*_steps.csv` files log the selected vector, all UCBs, `theta_hat`, and
lambda so this update sequence can be audited. `build_dataset.py` creates the
judge vectors; it does not contain the routing algorithm itself.

## Dataset and split

The default input is:

```text
data/routing_poc/big_dataset/routing_dataset.jsonl
```

The input may contain additional models. Use `--models` to select the action
set; records for other models are ignored. The script checks that every prompt
has exactly the selected models and that each model has an estimated compute
value. It then makes a fixed-seed random prompt-level split. `--test-prompts`
sets the number of held-out prompts; the remaining prompts are used for
training. For example, on the 6,000-prompt, six-model dataset:

Records with empty responses, incomplete/non-finite/out-of-range judge values,
invalid quality vectors or outcomes, or all-zero judge metrics are excluded.
Clean pairs from incomplete prompt groups are retained for training and
per-model prediction metrics; they are not discarded just because another
model's pair for the same prompt is invalid. The 1,000 held-out prompt IDs are
selected from the raw dataset before cleaning, so cleaning cannot change the
test split. Invalid test pairs are not used in numerical metrics, and the
router replay uses the held-out prompts that still have exactly one clean
answer from every selected model, because it requires one context and outcome
per action. If there are no such held-out prompts, the run fails rather than
producing an invalid routing comparison.

To deliberately include pairs with empty responses or all-zero judge metrics,
pass `--no-cleaning`. This bypasses quality filtering but still requires the
structural fields needed by the experiment, such as all seven numeric judge
metrics, a six-dimensional quality vector, and a binary `Y` outcome.

- 1,000 held-out prompts for routing evaluation
- 5,000 prompts for training and five-fold cross-validation

No records from a test prompt are used for training or validation. Prompt-only
embeddings are cached in `<output-dir>/prompt_embeddings.npy`.

Five-fold CV records training and validation MSE for every epoch. The default
training budget is 100 epochs. The median best epoch across folds determines
the number of epochs for the final model.
The final model is trained on 90% of the training prompts, with the remaining
10% used only to record a final validation curve.

## Install

Use the project environment from the [repository README](../../README.md) and
install the experiment dependencies:

```bash
python -m pip install -r experiments/neural_routing/requirements.txt
```

The encoder downloads `all-MiniLM-L6-v2` the first time it is used.

## Run

From the repository root. Pass `--output-dir`; if you omit it, results go to
`src/neural_routing_experiment/results`.

```bash
python experiments/neural_routing/run_experiment.py \
  --dataset data/routing_poc/big_dataset/routing_dataset.jsonl \
  --models "deepseek-v4-flash,gemma-4-31b-it,nemotron-3-super-120b-a12b,ornith-1.0-35b,qwen3.6-35b-a3b,qwen3.8-flash" \
  --test-prompts 1000 \
  --output-dir experiments/neural_routing/results_6000
```

The default network has 58,759 trainable parameters. To compare stronger L2
regularization, run a separate output directory with `--weight-decay 0.001`.
The two dropout rates can be changed independently with
`--dropout-first` and `--dropout-second`.

The router's theoretical step sizes can be scaled independently with
`--eta-multiplier`, `--rho-multiplier`, and `--alpha-scale-multiplier`.
The eta multiplier defaults to `1/2`; rho uses the full theoretical value by
default, as does the alpha-scale multiplier. For example:

```bash
python experiments/neural_routing/run_experiment.py \
  --eta-multiplier 0.5 \
  --rho-multiplier 1.0 \
  --alpha-scale-multiplier 2.0
```

By default this trains the predictor. To skip training and reuse an existing
`test_predictions.npy`, use:

```bash
python experiments/neural_routing/run_experiment.py \
  --output-dir experiments/neural_routing/results \
  --no-train-model \
  --predictions experiments/neural_routing/results/test_predictions.npy
```

The cached prediction array must have one row per held-out test record in the
same deterministic order produced by the training run, with seven columns:
the six quality metrics followed by satisfaction. Cached mode still rebuilds
the actual judged contexts and the shared sigmoid/Bernoulli outcomes, then runs both the
actual-vector and cached-prediction routing comparisons. It does not load the
sentence encoder or train a neural network.

To train on all training prompts for exactly the requested number of epochs,
without cross-validation or a validation split, pass:

```bash
python experiments/neural_routing/run_experiment.py \
  --output-dir experiments/neural_routing/results \
  --epochs 100 \
  --train-without-validation
```

This mode uses the final epoch's model for test predictions.

## Algorithm comparisons and ablations on judged data

The notebook
[`judged_data_experiments.ipynb`](./judged_data_experiments.ipynb) adapts the
synthetic notebook's four algorithm comparisons and two router ablations
(No-Queue and No-Rho, compared with Ours) to
the 6,000-prompt judged dataset. It uses 5,000 prompts to train the neural
metric predictor and 1,000 held-out prompts for routing. Comparisons and
ablations run separately on both the true-judged and neural-predicted
contexts, using a shared Bernoulli reward matrix with probabilities
`sigmoid(theta_star.T @ x)`, generated from the held-out judged contexts using
the same outcome helper and seed for both context sources. The recorded judge
`Y` values are not routing rewards for this study. Each source produces its own
cost, satisfaction, constraint, model-selection, and ablation plots.

The dataset includes empty model responses and all-zero judge records. This
study retains those pairs and maps their judged context `x` to zero, so all
six model actions are available for each of the 1,000 routing prompts. Their
simulated reward is generated by the same sigmoid-Bernoulli rule (a zero `x`
has reward probability 0.5). The primal-dual GLM-UCB policy uses the
regularized logistic MLE, the GLM-UCB score, and the uncapped
`1 - epsilon + rho - Y` queue update. There is no synthetic perfect-fallback
action in the judged-data action set, so every selected model action updates
the design matrix. The study runs 100 randomized query-order replays by default.
There is no synthetic perfect-fallback action because none is present in the
judged-data action set. The exact queue target can exceed 1 when `rho > epsilon`;
it is kept uncapped to match the stated algorithm. Summary CSVs report
normal-approximation 95% confidence intervals across replay trials. With
`--paper-studies`, the runner exits after these studies instead of running the
separate judged-context routing comparisons.
The output includes cost, satisfaction, and constraint comparison plots for
epsilon values `0.20, 0.23, 0.26, 0.29, and 0.32`, plus matching metric
plots for the ablation variants at `epsilon=0.30`. Satisfaction plots include
a dotted `1 - epsilon` target line. The epsilon comparison also produces a
stacked model-selection plot for Ours only, with a table below showing each
model's selection percentage at every epsilon. Ablations use `epsilon=0.30`.

The study also runs a finite-horizon comparison at `epsilon=0.20` for
`T=100, 200, 500, 750, 1000`. For each replay, it randomly permutes the same
1,000 held-out examples and uses nested prefixes of that permutation, so each
horizon uses exactly T examples and all horizons reuse the existing judged
contexts and shared Bernoulli outcomes without regenerating `x` or `Y`. It
compares all four policies against one minimum-cost stationary randomized
model-only oracle satisfying the expected-satisfaction constraint over the
full 1,000-example held-out population. The fixed oracle avoids infeasible
short-prefix benchmarks when a sampled subset's best expected model success
falls just below the target, even though the full population admits a feasible
stationary policy. The per-round cost difference plot shows only Ours, in
blue, as online average cost minus the stationary-oracle cost; cumulative
regret and other horizon plots retain all four policies. Plots are generated
separately for true-judged and neural-predicted contexts. Trial and summary
data are saved as `horizon_comparison_trials.csv` and
`horizon_comparison_summary.csv`; empirical scaling exponents are recorded in
`empirical_studies_config.json` when at least two horizons have positive
regret with positive 95% confidence lower bounds.

To run only the finite-horizon comparison and skip the epsilon comparison and
ablation studies, add `--horizon-only` to the command. This still prepares
predictions and the shared judged-context reward matrix; pass
`--no-train-model --predictions PATH` to reuse cached predictions and skip
neural-model training as well. For example:

```bash
python experiments/neural_routing/run_experiment.py \
  --dataset data/routing_poc/big_dataset/routing_dataset.jsonl \
  --models "deepseek-v4-flash,nemotron-3-super-120b-a12b,ornith-1.0-35b,qwen3.6-35b-a3b,qwen3.8-flash" \
  --test-prompts 1000 \
  --seed 20241103 \
  --no-cleaning \
  --horizon-only \
  --study-trials 100 \
  --output-dir experiments/neural_routing/results_6000_judged_horizon
```

The horizon-only run writes only the horizon CSVs, plots, and config in
`paper_studies/`; use a separate output directory if you want to preserve
artifacts from a prior full study run.

For a five-user personalization comparison, use `--multi-user-only`. Each
user routes all 1,000 held-out prompts with a distinct independently sampled
`theta` vector with strictly positive elements, normalized to the configured
`--theta-scale`. The
personalized learner maintains a separate logistic model for each user; the
pooled baseline updates one logistic model from observations across all five
users. This comparison uses `epsilon=0.30`. Both methods use the same per-user
generated outcomes and prompt order, and the
comparison is run for true-judged and neural-predicted contexts. It writes
per-trial and summary CSVs plus satisfaction, cost, and constraint plots under
`paper_studies/`. Generated satisfaction plots use a y-axis starting at `0.3`;
cost plots use a y-axis from `0.4` to `0.5`, with exact labels for means below
`0.4`. The horizon-only and multi-user-only flags are mutually exclusive.

```bash
python experiments/neural_routing/run_experiment.py \
  --dataset data/routing_poc/big_dataset/routing_dataset.jsonl \
  --models "deepseek-v4-flash,nemotron-3-super-120b-a12b,ornith-1.0-35b,qwen3.6-35b-a3b,qwen3.8-flash" \
  --test-prompts 1000 \
  --seed 20241103 \
  --no-cleaning \
  --multi-user-only \
  --study-trials 100 \
  --output-dir experiments/neural_routing/results_6000_judged_multi_user
```

As with the other study-only flags, use `--no-train-model --predictions PATH`
to reuse cached predictions. A separate output directory avoids overwriting
other study artifacts.

The notebook writes new artifacts to
`results_6000_judged_studies/`; it does not overwrite existing `results_6000/`
files. To run the study from the repository root without Jupyter:

```bash
python experiments/neural_routing/run_experiment.py \
  --dataset data/routing_poc/big_dataset/routing_dataset.jsonl \
  --models "deepseek-v4-flash,gemma-4-31b-it,nemotron-3-super-120b-a12b,ornith-1.0-35b,qwen3.6-35b-a3b,qwen3.8-flash" \
  --test-prompts 1000 \
  --seed 20241103 \
  --no-cleaning \
  --paper-studies \
  --study-trials 100 \
  --output-dir experiments/neural_routing/results_6000_judged_studies
```

`--paper-studies` requires `--no-cleaning`; this is necessary to preserve all
1,000 held-out prompts instead of routing only the small subset with six
non-empty model responses. While running, the study prints the current context
and epsilon, replay-batch progress, elapsed time, and an estimated time
remaining; progress is flushed to the terminal as it is produced.

Router hyperparameters can be overridden from the command line:

```bash
python experiments/neural_routing/run_experiment.py \
  --output-dir experiments/neural_routing/results \
  --alpha-scale 0.002 \
  --eta-reference 0.5 \
  --rho-reference 0.15
```

These control:

```text
alpha_t = alpha_scale * theoretical_alpha_t
xi = (1 - nu) / epsilon
C_eta = 1 / ((1 - xi) * epsilon * sqrt(2 * log(4 / delta)))
C_rho = 5 * sqrt(2 * log(4 / delta))
eta = C_eta / sqrt(T)
rho = C_rho / sqrt(T)
```

The overrides also apply in cached mode with `--no-train-model`.

Useful overrides:

```bash
python experiments/neural_routing/run_experiment.py \
  --dataset data/routing_poc/big_dataset/routing_dataset.jsonl \
  --output-dir experiments/neural_routing/results \
  --seed 20241103 \
  --epochs 100 \
  --hidden-size 256 \
  --hidden-size-2 128 \
  --cv-folds 5
```

The experiment uses explicit estimated compute values in
`run_experiment.py` because no authoritative 11-model cost table exists in the
repository. Replace those values with measured costs before treating cost
comparisons as production measurements.

## Outputs

The output directory contains:

- `cross_validation_history.csv`: train and validation MSE per fold and epoch
- `cross_validation_summary.csv`: best epoch/loss for each fold
- `final_training_history.csv`: final training/validation curve
- `training_performance_fold1.png`: fold training progress
- `training_performance_final.png`: final model training progress
- `routing_true_judged_steps.csv`: decisions using actual judge vectors
- `routing_neural_predicted_steps.csv`: decisions using predicted vectors
- `actual_judged/poc_results_1000/`: standard POC-compatible results and
  plots for actual judge vectors
- `neural_predicted/poc_results_1000/`: the same standard result set for
  neural predicted vectors
- `merged_poc_results_1000/`: overlaid plots and merged CSVs comparing both
  approaches directly
- `routing_satisfaction_comparison.png`: cumulative held-out satisfaction
- `epsilon_comparison.csv`: both routing cases and neural-minus-true
  differences for epsilon values `0.10` through `0.40`
- `avg_satisfaction_vs_epsilon.png`: realized satisfaction by target epsilon
- `realized_delta_vs_epsilon.png`: realized constraint shortfall by target epsilon
- `satisfaction_exceeded_rate_vs_epsilon.png`: percentage of independent
  routing trials whose average satisfaction exceeds the required
  `1 - epsilon` threshold
- `satisfaction_regret_vs_epsilon.png`: cumulative regret relative to the
  per-prompt oracle
- `avg_cost_vs_epsilon.png`: average normalized cost
- `comparison.json`: average satisfaction, average cost, and constraint status
- `comparison.json` also contains train and held-out test MSE and MAE for each
  model
- `experiment_config.json`: split, encoder, model, and cost configuration
- `prompt_embeddings.npy`: cached prompt-only embeddings
- `test_predictions.npy`: neural predictions for held-out records

## Regret, epsilon, and delta

For each held-out prompt, the oracle chooses the cheapest model among those
with the highest actual judged `Y`. Satisfaction regret is the oracle's `Y`
minus the selected model's `Y`; cumulative and mean regret are reported.
Cost regret is selected normalized cost minus the oracle's normalized cost.

All epsilon plots show the full sweep beginning at `0.10`:
`0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40`.
The shared router uses
`eta = C_eta / sqrt(T)` and `rho = C_rho / sqrt(T)`, with `nu = 0.9`,

and

`rho(T) = 0.15 * sqrt(100 / T)`.

For the default `epsilon=0.20` and `delta=0.05`, at `T=1000`,
`xi=0.5`, `C_eta` is approximately `3.3779`, `C_rho` is approximately
`14.8021`, so eta is approximately `0.1068` and rho is approximately
`0.4681`.

The UCB confidence bonus remains exactly
`alpha_t = 0.002 * theoretical_alpha_t`, where
`theoretical_alpha_t` is computed by `compute_theoretical_alpha(t)` in
`src/compare_llms.py`. The UCB is not clipped after adding this bonus.
For each case, `realized_epsilon` is `1 - mean(Y)`, and `realized_delta` is
`max(0, required_satisfaction - mean(Y))`. The
`satisfaction_exceeded_rate` metric is the fraction of prompts for which the
selected binary satisfaction exceeds the required `1 - epsilon` threshold.
The `neural_minus_true` rows in `epsilon_comparison.csv` directly show the
difference between the two approaches at each target epsilon.

Each `poc_results_1000/` directory contains the same files as the existing
`data/routing_poc/poc_results_1000/` directory:

- `poc_default_trials.csv`
- `poc_epsilon_sweep.csv`
- `poc_streaming_steps.csv`
- `poc_config.json`
- `poc_cost_vs_epsilon.png`
- `poc_satisfaction_vs_epsilon.png`
- `poc_model_selection_vs_epsilon.png`

The merged directory contains:

- `merged_poc_cost_vs_epsilon.png`
- `merged_poc_satisfaction_vs_epsilon.png`
- `merged_poc_realized_delta_vs_epsilon.png`
- `merged_poc_satisfaction_exceeded_rate_vs_epsilon.png`
- `merged_poc_model_selection_vs_epsilon.png`
- `merged_poc_epsilon_sweep.csv`
- `merged_poc_default_trials.csv`
