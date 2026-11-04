# Neural routing experiment

This experiment compares two ways to provide contexts to the existing
`StreamingRouter` in `src/compare_llms.py`:

1. **Judged vectors:** use the six-dimensional `quality_vector` already
   produced by the Muse judge.
2. **Neural vectors:** encode each prompt/answer pair with
   `sentence-transformers/all-MiniLM-L6-v2`, append a one-hot model ID, and
   predict all seven Muse metrics with a small PyTorch MLP. The predicted first
   six metrics become the router context.

   The default predictor is a two-hidden-layer MLP:
   `input -> 256 -> 128 -> 7`, with ReLU activations and dropout.

Both approaches use the same counterfactual outcome environment. For each
prompt/model, the judged six-dimensional quality vector is normalized to
`true_x`, then

```text
p = sigmoid(THETA_STAR.T @ true_x)
Y ~ Bernoulli(p)
```

with `5 * THETA_STAR`, where `THETA_STAR` is the existing unit-norm vector
from `src/compare_llms.py`. The resulting theta has norm 5. The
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

The intended input is the 2,000-prompt, 11-model judged file under
`data/routing_poc/big_dataset/`. The script checks that every prompt has the
same number of models and that each model has an estimated compute value. It
then makes a fixed-seed random prompt-level split (half train, half test). On
the default 2,000-prompt file that is:

- 1,000 prompts for training and five-fold cross-validation
- 1,000 held-out prompts for routing evaluation

No records from a test prompt are used for training or validation. Text
embeddings are cached in `<output-dir>/text_embeddings.npy`.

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
  --output-dir experiments/neural_routing/results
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
eta(T)  = eta_reference * sqrt(100 / T)
rho(T)  = rho_reference * sqrt(100 / T)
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
- `satisfaction_regret_vs_epsilon.png`: cumulative regret relative to the
  per-prompt oracle
- `realized_delta_vs_epsilon.png`: constraint shortfall
- `avg_cost_vs_epsilon.png`: average normalized cost
- `comparison.json`: average satisfaction, average cost, and constraint status
- `experiment_config.json`: split, encoder, model, and cost configuration
- `text_embeddings.npy`: cached text embeddings
- `test_predictions.npy`: neural predictions for held-out records

## Regret, epsilon, and delta

For each held-out prompt, the oracle chooses the cheapest model among those
with the highest actual judged `Y`. Satisfaction regret is the oracle's `Y`
minus the selected model's `Y`; cumulative and mean regret are reported.
Cost regret is selected normalized cost minus the oracle's normalized cost.

The requested epsilon sweep uses `0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40`.
The shared router uses the horizon-scaled step size
`eta(T) = 0.5 * sqrt(100 / T)`,

and

`rho(T) = 0.15 * sqrt(100 / T)`.

Thus, at `T=1000`, eta is approximately `0.1581` and rho is approximately
`0.0474`; both are constant across the epsilon sweep.

The UCB confidence bonus remains exactly
`alpha_t = 0.002 * theoretical_alpha_t`, where
`theoretical_alpha_t` is computed by `compute_theoretical_alpha(t)` in
`src/compare_llms.py`. The UCB is not clipped after adding this bonus.
For each case, `realized_epsilon` is `1 - mean(Y)`, and `realized_delta` is
`max(0, required_satisfaction - mean(Y))`. The `neural_minus_true` rows in
`epsilon_comparison.csv` directly show the difference between the two
approaches at each target epsilon.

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
- `merged_poc_model_selection_vs_epsilon.png`
- `merged_poc_epsilon_sweep.csv`
- `merged_poc_default_trials.csv`
