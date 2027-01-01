# Experiments

The research reference is Anjarlekar, Etesami, and Srikant, “Chance-Constrained
Personalized LLM Routing with Online Preference Learning,”
[arXiv:2610.22695v1](https://arxiv.org/abs/2610.22695). This repository
explores the paper's cost-aware, satisfaction-constrained routing themes
through neural-context and synthetic experiment tracks. The individual
guides provide commands, study questions, and implementation details.

There are two experiment tracks. Choose the one that matches the question:

| Track | Use it to answer | Entry point | Data and output |
| --- | --- | --- | --- |
| [Neural routing](./neural_routing/README.md) | Does replacing judged context features with neural predictions change routing? What do the policy baselines, ablations, horizon, and personalization studies show? | `python experiments/neural_routing/run_experiment.py` | Local judged JSONL; predictions, metrics, and studies go under `--output-dir` |
| [Synthetic routing](./synthetic/README.md) | Does the routing algorithm behave as expected in a controlled, known reward environment? | `python experiments/synthetic/run_experiments.py` | No real dataset or API; the full suite writes `icml_llm_routing_results/` in the current directory |

The neural runner trains the metric predictor and runs policy comparisons,
ablations, and horizon studies by default. Use `--no-last-epoch` to select the
epoch by cross-validation, or `--no-paper-studies` to run the direct
judged-vs-predicted router comparison instead. Its default output is
`src/neural_routing_experiment/results`; passing `--output-dir` keeps
artifacts with the experiment.

The synthetic suite is not a substitute for the judged-data experiment: it
isolates algorithm behavior under a specified synthetic environment, while
the neural track measures the effect of predicted contexts on a judged
dataset using a simulated reward model. Both tracks explore complementary
questions about routing behavior and context quality.
