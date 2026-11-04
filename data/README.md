# Data

This directory contains datasets and generated artifacts used by the routing
experiments.

- [`prism_alignment_5_models/`](./prism_alignment_5_models/) contains the
  PRISM builder, judge, and local JSONL records. Generate `dataset.jsonl`
  with `generate_dataset.py` if it is not already on disk.
- [`routing_poc/`](./routing_poc/) contains the real-model routing dataset,
  parsed quality vectors, and POC replay artifacts.

Large JSONL files are local experiment data. Do not commit API keys or
responses generated from private inputs.
