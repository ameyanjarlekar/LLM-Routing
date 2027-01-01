# Synthetic routing: experiment guide

The synthetic track is the controlled benchmark for the repository's online
routing algorithm. It asks whether the policy and its theoretical design
choices behave as expected when the reward-generating environment is known.
It does not call an LLM API or use the judged JSONL dataset.

## Run the suite

From the repository root, install the experiment dependencies if needed and
run the complete suite:

```powershell
python -m pip install numpy pandas matplotlib scipy
python experiments/synthetic/run_experiments.py
```

The script has no command-line switches: it runs all nine experiments in
sequence. Results go to `icml_llm_routing_results/` under the current working
directory, with error-bar outputs in its `errorbars/` subdirectory. The
interactive notebook is a separate workflow and writes to
`poc_results_synthetic_theoretical_steps/`.

## What is being simulated

The runner constructs a known contextual reward environment with eight
features, five model actions, and a perfect fallback action. The fallback has
cost 1.0; the five model costs are explicitly set in the script. The default
main horizon is 1,000, with `epsilon=0.20` and `delta=0.05`. A fixed seed
controls generated environments, query orders, and trials.

The constrained objective is to minimize routing cost while keeping average
binary satisfaction at or above `1 - epsilon`. The learner sees one context
per action at each step, chooses one action, observes only that action's
reward, and updates its model and dual queue. Because the environment is
specified in code, the suite can compare policies with known reward
probabilities and oracle policies. It is a controlled algorithm test, not a
measurement of real model quality, latency, or billing cost.

The protocol constants near the top of
[`run_experiments.py`](./run_experiments.py) include `REFERENCE_T=100`,
`REFERENCE_ETA=0.5`, `REFERENCE_RHO=0.15`, and
`FROZEN_ALPHA_SCALE=0.005`. The run prints the horizon-scaled values and the
theoretical `rho_max*` reference. These constants describe this synthetic
protocol; they are not automatically the defaults for the judged-data neural
runner. See the [neural routing guide](../neural_routing/README.md) for that
runner's distinct defaults and data assumptions.

## Why each experiment exists

The complete script runs these experiments in order:

| # | Study | Question |
| --- | --- | --- |
| 1 | Main performance | How do the routing policies compare on the reference synthetic environment in satisfaction and cost? |
| 2 | Chance constraint | How often does the policy satisfy the required satisfaction threshold across independent trials? |
| 3 | Epsilon sweep | How does changing the allowed satisfaction shortfall change routing behavior and cost? |
| 4 | Delta sweep | How sensitive are the results to the confidence/chance-constraint probability parameter? |
| 5 | Personalization | Does learning separate preferences per user help compared with one shared learner? This is the corrected global-vs-personalized comparison. |
| 6 | Ablations | What changes when queue control, safety margin, or other policy components are removed? |
| 7 | Context robustness | How sensitive is routing to perturbations in the supplied contexts? |
| 8 | Finite-horizon cost-gap scaling | How does cumulative cost gap change with horizon, and what empirical scaling exponent is observed against the stationary oracle? |
| 9 | Confidence calibration | What confidence-radius scale performs empirically well in this simulation? |

Each study writes trial-level data where applicable, summary tables, and
plots into the results directory. The experiment functions and their output
names are listed in
[`run_experiments.py`](./run_experiments.py); the script prints the final
results location when the suite completes.

## How this connects to the paper

The research reference is Anjarlekar, Etesami, and Srikant,
[*Chance-Constrained Personalized LLM Routing with Online Preference
Learning*](https://arxiv.org/abs/2610.22695) (arXiv:2610.22695v1, 2026;
[DOI 10.48550/arXiv.2610.22695](https://doi.org/10.48550/arXiv.2610.22695)).
Its Section 3 formulates a chance constraint on realized binary satisfaction;
Algorithm 1 and Eqs. 19–21 combine optimistic GLM estimates with a
cost-versus-satisfaction-queue action rule. Theorem 5.4 gives a
high-probability satisfaction guarantee and sublinear expected cost regret
under its assumptions, including a known fallback with satisfaction
probability strictly above `1 - epsilon`, and for sufficiently large
horizons.

This synthetic suite exercises related components in a controlled setting:
contextual rewards, queue control, a fallback, baselines, ablations, and
finite-horizon oracle comparisons. Its perfect fallback is a special case of
a reliable fallback, but the suite's environment and experimental protocol
are repository-specific. In particular, the configured reference values
`REFERENCE_ETA=0.5` and `REFERENCE_RHO=0.15` at `T=100` are not the
paper's Eq. 21 parameter values. The suite has nine studies, while the paper's
Section 6 reports comparison, ablation, real-LLM, personalization, and
horizon experiments; matching some study themes does not reproduce those
experiments or validate the theorem.

The core real-model router is in
[`src/compare_llms.py`](../../src/compare_llms.py); this synthetic suite
instead uses its own generated environment and code path.

Interpret the paper-related statistics carefully:

- The Experiment 8 exponent is an empirical estimate from the tested
  horizons; it is not a proof of a theoretical `O(sqrt(T))` bound.
- Experiment 9's calibrated confidence scale is an empirical choice, not a
  theoretically valid confidence guarantee.
- Synthetic model costs, contexts, and rewards are generated or configured;
  they are not measurements from serving real models.
- The paper's finite-horizon `rho_max*` expectation margin and the algorithm's
  queue parameter `rho` in Eq. 21 are different quantities. The runner
  reports a finite-horizon reference, but its configured `REFERENCE_RHO`
  should not be presented as the paper's formula or as a theorem guarantee.

## Neural-data companion

Use the [neural routing experiment](../neural_routing/README.md) when the
question is specifically whether predicted judge features can stand in for
judged features on a real judged dataset. That experiment still simulates
Bernoulli routing rewards; it is not a live API benchmark. The synthetic
suite instead isolates the algorithm under a known reward model.
