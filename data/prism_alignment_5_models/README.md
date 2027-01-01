# PRISM alignment data

This folder contains the PRISM builder, the resumable Muse-judge pipeline, and
JSONL dataset snapshots tracked in this repository. Check the upstream PRISM
dataset terms and attribution requirements before redistributing these files
or publishing newly generated judgments.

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
rerunning the command resumes completed records. Review the output before
committing it; generated judge records are not automatically suitable for
public release.
