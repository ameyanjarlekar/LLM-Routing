#!/usr/bin/env python3
"""Run the run_routing.py online algorithm on the held-out judged prompts."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
DATASET = ROOT / "data" / "routing_poc" / "big_dataset" / "routing_dataset.jsonl"
OUTPUT = Path(__file__).resolve().parent / "tmp1"
SEED = 20241103
QUALITY_DIMENSIONS = 6
THETA_SCALE = 5.0
COMPUTE_VALUES = {
    "beam-1.0": 1.0,
    "deepseek-v4-flash": 70.0,
    "deepseek-v4.1-flash": 70.0,
    "gemma-4-31b-it": 31.0,
    "glm-5.3": 500.0,
    "nemotron-3-super-120b-a12b": 120.0,
    "ornith-1.0-35b": 35.0,
    "qwen3-coder-next": 80.0,
    "qwen3.6-35b-a3b": 35.0,
    "qwen3.8-27b": 27.0,
    "qwen3.8-flash": 27.0,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--n-test-prompts", type=int, default=1000)
    return parser.parse_args()


def load_records(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            metrics = record.get("judge_metrics") or {}
            if (
                len(record.get("quality_vector", [])) != QUALITY_DIMENSIONS

                or not all(
                    metric in metrics
                    for metric in (
                        "correctness",
                        "relevance",
                        "completeness",
                        "clarity",
                        "instruction_following",
                        "safety",
                        "satisfaction",
                    )
                )
            ):
                continue
            records.append(record)
    if not records:
        raise ValueError(f"No complete judged records found in {path}.")
    return records


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    records = load_records(args.dataset)
    models = sorted({record["model"] for record in records})
    prompt_ids = sorted({int(record["query_id"]) for record in records})
    if args.n_test_prompts > len(prompt_ids):
        raise ValueError("Requested more test prompts than the dataset contains.")
    if any(model not in COMPUTE_VALUES for model in models):
        raise ValueError("A model is missing from COMPUTE_VALUES.")

    shuffled = np.asarray(prompt_ids, dtype=int)
    np.random.default_rng(args.seed).shuffle(shuffled)
    test_prompts = sorted(shuffled[len(shuffled) // 2 :].tolist())
    test_prompts = test_prompts[: args.n_test_prompts]
    grouped: dict[int, list[dict[str, Any]]] = {}
    for record in records:
        query_id = int(record["query_id"])
        if query_id in set(test_prompts):
            grouped.setdefault(query_id, []).append(record)

    sys.path.insert(0, str(SRC))
    import compare_llms as routing

    routing.MODELS = models
    routing.K = len(models)
    compute_values = np.asarray([COMPUTE_VALUES[model] for model in models])
    routing.COMPUTE_VALUES = compute_values
    routing.COSTS = compute_values / np.max(compute_values)
    routing.OUTPUT_DIR = args.output_dir
    args.output_dir.mkdir(parents=True, exist_ok=True)

    learner = routing.StreamingRouter(
        horizon=len(test_prompts),
        epsilon=routing.EPSILON,
    )
    contexts = []
    outcomes = []
    rows = []
    outcome_rng = np.random.default_rng(args.seed + 70000)
    for step, query_id in enumerate(test_prompts, 1):
        prompt_records = sorted(
            grouped[query_id], key=lambda record: models.index(record["model"])
        )
        if len(prompt_records) != len(models):
            raise ValueError(f"Prompt {query_id} does not have every model.")
        raw_context = np.asarray(
            [record["quality_vector"] for record in prompt_records], dtype=float
        )
        context = raw_context / np.sqrt(QUALITY_DIMENSIONS)
        theta_star = routing.THETA_STAR * THETA_SCALE
        probabilities = 1.0 / (
            1.0 + np.exp(-context @ theta_star)
        )
        prompt_outcomes = (
            outcome_rng.random(len(models)) < probabilities
        ).astype(int)
        result = learner.step(context, prompt_outcomes)
        selected = result["selected_action"]
        contexts.append(context)
        outcomes.append(prompt_outcomes)
        row = {
            "step": step,
            "query_id": query_id,
            "selected_action": selected,
            "selected_model": models[selected],
            "observed_satisfaction": result["observed_y"],
            "selected_model_compute": float(compute_values[selected]),
            "normalized_cost": result["cost"],
            "lambda": result["lambda"],
        }
        for index, model in enumerate(models):
            row[f"ucb_{model}"] = float(result["ucbs"][index])
        rows.append(row)
        print(
            f"Prompt {step}/{len(test_prompts)}: selected {models[selected]}; "
            f"satisfaction={result['observed_y']}; cost={result['cost']:.4f}"
        )

    summary = learner.summarize()
    summary_row = {
        "trial": 0,
        "avg_satisfaction": summary["avg_satisfaction"],
        "avg_cost": summary["avg_cost"],
        "required_satisfaction": summary["required_satisfaction"],
        "constraint_satisfied": summary["constraint_satisfied"],
    }
    for index, model in enumerate(models):
        summary_row[f"usage_{model}"] = summary["usage_frequency"][index]
    write_rows(args.output_dir / "poc_streaming_steps.csv", rows)
    write_rows(args.output_dir / "poc_default_trials.csv", [summary_row])
    epsilon_frame = routing.run_epsilon_sweep(
        X=np.asarray(contexts),
        Y=np.asarray(outcomes),
    )
    epsilon_frame.to_csv(args.output_dir / "poc_epsilon_sweep.csv", index=False)
    routing.plot_main_poc_figures(epsilon_frame)
    with (args.output_dir / "poc_config.json").open("w", encoding="utf-8") as stream:
        json.dump(
            {
                "dataset": str(args.dataset),
                "models": models,
                "compute_values": compute_values.tolist(),
                "costs": routing.COSTS.tolist(),
                "D": routing.D,
                "epsilon": routing.EPSILON,
                "delta": routing.DELTA,
                "T": len(test_prompts),
                "N_TRIALS": routing.N_TRIALS,
                "eta_rule": "eta(T) = ETA_REFERENCE * sqrt(T_REFERENCE / T)",
                "rho_rule": "rho(T) = RHO_REFERENCE * sqrt(T_REFERENCE / T)",
                "alpha_formula": "alpha_t = 0.002 * theoretical_alpha_t",
                "satisfaction_model": (
                    "Y ~ Bernoulli(sigmoid(THETA_STAR.T @ true_x)); "
                    "true_x is the normalized judged quality vector"
                ),
                "theta_star": (routing.THETA_STAR * THETA_SCALE).tolist(),
                "theta_scale": THETA_SCALE,
                "outcome_seed": args.seed + 70000,
                "routing_order": "sequential held-out prompt order",
                "seed": args.seed,
            },
            stream,
            indent=2,
        )
    print(json.dumps(summary_row, indent=2))
    print(f"Results saved to {args.output_dir}")


if __name__ == "__main__":
    main()
