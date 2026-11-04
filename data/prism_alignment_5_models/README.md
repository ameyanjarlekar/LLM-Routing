# PRISM alignment data

This folder contains the PRISM builder, the resumable Muse-judge pipeline, and
local JSONL artifacts. The JSONL files are not stored in Git.

From the repository root, generate `dataset.jsonl` if it is missing:

```bash
python data/prism_alignment_5_models/generate_dataset.py
```

Then run the judge:

```bash
export LUMEN_API_KEY="your-lumen-api-key"
python data/prism_alignment_5_models/judge_dataset.py
```

The default input and output are `dataset.jsonl` and `dataset_judged.jsonl`
next to these scripts. The judge appends and flushes records as it works, so
rerunning the command resumes completed records.
