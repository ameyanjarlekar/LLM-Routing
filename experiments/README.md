# Experiments

- [`neural_routing/`](./neural_routing/) compares judged quality vectors with
  neural predictions and runs the online router.
- [`synthetic/`](./synthetic/) contains the standalone synthetic experiment
  runner and notebook.

Pass `--output-dir experiments/neural_routing/results` so generated
predictions, embeddings, CSVs, and plots stay next to the neural experiment.
If you omit that flag, `run_experiment.py` writes to
`src/neural_routing_experiment/results`. Synthetic results go to
`icml_llm_routing_results/` in the directory you run from.
