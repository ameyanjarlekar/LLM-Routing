# Data

This directory contains dataset snapshots and generated artifacts used by the
routing experiments. Some JSONL snapshots are tracked in Git; new API
responses, judgments, and derived files may be local outputs.
Tracked JSONL files use Git LFS; install Git LFS and pull the LFS objects if
the files appear as small pointer files after cloning.

- [`prism_alignment_5_models/`](./prism_alignment_5_models/) contains the
  PRISM builder, judge, and local JSONL records. Generate `dataset.jsonl`
  with `generate_dataset.py` if it is not already on disk.
- [`routing_poc/`](./routing_poc/) contains the real-model routing dataset,
  parsed quality vectors, and POC replay artifacts.

Before adding or redistributing data, verify its source license, attribution
requirements, and whether prompts or generated records contain material that
should not be public. Never commit API keys or responses generated from
private inputs.
