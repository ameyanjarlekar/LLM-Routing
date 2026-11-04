# Synthetic experiments

`run_experiments.py` and `LLM_routing.ipynb` implement the standalone
synthetic routing experiments. They do not load the real-model datasets under
`data/` and do not need an API key.

Run from the repository root. The script writes `icml_llm_routing_results/`
in the current working directory.

```bash
python experiments/synthetic/run_experiments.py
```
