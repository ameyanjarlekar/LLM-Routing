#!/usr/bin/env python3
"""Compare routing with judged quality vectors against neural predictions."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

try:
    import torch
    from sentence_transformers import SentenceTransformer
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
except ModuleNotFoundError:
    torch = None
    SentenceTransformer = None
    nn = None


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
DEFAULT_DATASET = ROOT / "data" / "routing_poc" / "big_dataset" / "routing_dataset.jsonl"
DEFAULT_OUTPUT = SRC / "neural_routing_experiment" / "results"
DEFAULT_MODELS = [
    "deepseek-v4-flash",
    "gemma-4-31b-it",
    "nemotron-3-super-120b-a12b",
    "ornith-1.0-35b",
    "qwen3.6-35b-a3b",
    "qwen3.8-flash",
]
METRICS = [
    "correctness",
    "relevance",
    "completeness",
    "clarity",
    "instruction_following",
    "safety",
    "satisfaction",
]
QUALITY_DIMENSIONS = 6
DEFAULT_THETA_SCALE = 3.0

# These are intentionally explicit estimates because the repository has no
# authoritative 11-model compute table. Edit with measured values if available.
ESTIMATED_COMPUTE = {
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
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    cleaning_group = parser.add_mutually_exclusive_group()
    cleaning_group.add_argument(
        "--no-cleaning",
        dest="no_cleaning",
        action="store_true",
        help=(
            "Keep selected judged pairs even when responses are empty or "
            "judge metrics are all zero (the default). Structural fields are "
            "still required."
        ),
    )
    cleaning_group.add_argument(
        "--cleaning",
        dest="no_cleaning",
        action="store_false",
        help="Exclude empty, invalid, and all-zero judged pairs.",
    )
    parser.set_defaults(no_cleaning=True)
    parser.add_argument(
        "--paper-studies",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Run algorithm comparisons and ablations on held-out judged "
            "contexts with simulated Bernoulli rewards (default; use "
            "--no-paper-studies to disable)."
        ),
    )
    parser.add_argument(
        "--horizon-only",
        action="store_true",
        help=(
            "Run only the finite-horizon comparison from the paper studies "
            "(T=100, 200, 500, 750, 1000)."
        ),
    )
    parser.add_argument(
        "--multi-user-only",
        action="store_true",
        help=(
            "Run only the five-user personalization comparison, contrasting "
            "a separate theta per user with one shared theta."
        ),
    )
    parser.add_argument(
        "--study-trials",
        type=int,
        default=100,
        help="Randomized query-order replays per paper-study setting (default: 100).",
    )
    parser.add_argument(
        "--models",
        default=",".join(DEFAULT_MODELS),
        help="Comma-separated model IDs to retain from the judged dataset.",
    )
    parser.add_argument(
        "--test-prompts",
        type=int,
        default=1000,
        help="Number of prompt IDs reserved for routing evaluation (default: 1000).",
    )
    parser.add_argument(
        "--validation-prompts",
        type=int,
        default=1000,
        help=(
            "Number of prompt IDs reserved for validation, or used to "
            "reproduce a cached prediction run's split (default: 1000; use 0 "
            "to disable the separate validation split)."
        ),
    )
    parser.add_argument(
        "--neural-predicted-only",
        action="store_true",
        help=(
            "Run paper-study policies and ablations only with neural-predicted "
            "contexts; judged contexts still generate shared feedback."
        ),
    )
    parser.add_argument("--encoder", default="all-MiniLM-L6-v2")
    parser.add_argument("--seed", type=int, default=20241103)
    parser.add_argument(
        "--theta-scale",
        type=float,
        default=DEFAULT_THETA_SCALE,
        help=(
            "Scale applied to the unit-norm THETA_STAR when generating "
            "Bernoulli outcomes; default is 3.0."
        ),
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Neural training epochs (default: 100).",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--hidden-size-2", type=int, default=64)
    parser.add_argument(
        "--dropout",
        type=float,
        default=None,
        help="Set both hidden-layer dropout rates.",
    )
    parser.add_argument("--dropout-first", type=float, default=0.1)
    parser.add_argument("--dropout-second", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument(
        "--cv-folds",
        "--cv",
        dest="cv_folds",
        type=int,
        default=5,
        help="Number of prompt-level cross-validation folds.",
    )
    parser.add_argument(
        "--train-without-validation",
        action="store_true",
        help=(
            "Train on all training prompts for --epochs and use the final "
            "epoch; skip cross-validation and validation."
        ),
    )
    parser.add_argument(
        "--last-epoch",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Use the model after the final --epochs epoch (default for "
            "training); --no-last-epoch selects the cross-validation epoch. "
            "Disabled by default with --train-without-validation or "
            "--no-train-model."
        ),
    )
    parser.add_argument(
        "--train-model",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Train the neural predictor; use --no-train-model to reuse cached predictions.",
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=None,
        help="Cached prediction file used with --no-train-model.",
    )
    parser.add_argument("--alpha-scale", type=float, default=None)
    parser.add_argument(
        "--eta-multiplier",
        type=float,
        default=1.0 / 2.0,
        help="Multiplier applied to theoretical eta; defaults to one-half of the theoretical value.",
    )
    parser.add_argument(
        "--rho-multiplier",
        type=float,
        default=1.0,
        help="Multiplier applied to theoretical rho; defaults to the unscaled theoretical value.",
    )
    parser.add_argument(
        "--alpha-scale-multiplier",
        type=float,
        default=1.0,
        help="Multiplier applied to alpha_scale; default preserves current behavior.",
    )
    args = parser.parse_args()
    if args.last_epoch is None:
        args.last_epoch = args.train_model and not args.train_without_validation
    if args.horizon_only or args.multi_user_only:
        if not args.paper_studies:
            parser.error(
                "--horizon-only/--multi-user-only cannot be combined with "
                "--no-paper-studies."
            )
        args.paper_studies = True
    args.models = [model.strip() for model in args.models.split(",")]
    if not args.models or any(not model for model in args.models):
        parser.error("--models must contain non-empty model IDs.")
    if len(set(args.models)) != len(args.models):
        parser.error("--models must not contain duplicates.")
    if args.test_prompts is not None and args.test_prompts < 1:
        parser.error("--test-prompts must be greater than zero.")
    if args.validation_prompts < 0:
        parser.error("--validation-prompts must be non-negative.")
    if args.validation_prompts and args.train_without_validation:
        parser.error(
            "--validation-prompts cannot be combined with "
            "--train-without-validation."
        )
    if args.last_epoch and args.train_without_validation:
        parser.error(
            "--last-epoch cannot be combined with --train-without-validation."
        )
    if args.last_epoch and not args.train_model:
        parser.error("--last-epoch requires model training.")
    if args.study_trials < 1:
        parser.error("--study-trials must be greater than zero.")
    if args.neural_predicted_only and not args.paper_studies:
        parser.error("--neural-predicted-only requires --paper-studies.")
    if args.horizon_only and args.multi_user_only:
        parser.error("--horizon-only and --multi-user-only cannot be combined.")
    if not math.isfinite(args.theta_scale) or args.theta_scale < 0.0:
        parser.error("--theta-scale must be a finite non-negative number.")
    if args.paper_studies and not args.no_cleaning:
        parser.error(
            "--paper-studies/--horizon-only/--multi-user-only requires --no-cleaning so failed responses can "
            "be retained as zero-context actions."
        )
    if args.dropout is not None:
        args.dropout_first = args.dropout
        args.dropout_second = args.dropout
    for name in ("dropout_first", "dropout_second"):
        if not 0.0 <= getattr(args, name) < 1.0:
            parser.error(f"--{name.replace('_', '-')} must be in [0, 1).")
    if args.weight_decay < 0.0:
        parser.error("--weight-decay must be non-negative.")
    for name in ("eta_multiplier", "rho_multiplier", "alpha_scale_multiplier"):
        if getattr(args, name) <= 0.0:
            parser.error(f"--{name.replace('_', '-')} must be greater than zero.")
    return args


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)


def load_records(
    path: Path, selected_models: set[str], clean: bool = True
) -> list[dict[str, Any]]:
    records = []
    skipped_invalid = 0
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"Line {line_number} is not an object.")
            if record.get("judge_metrics") is None:
                continue
            if record["model"] not in selected_models:
                continue
            response = record.get("response")
            metrics = record["judge_metrics"]
            quality_vector = record.get("quality_vector")
            try:
                metric_values = [float(metrics[metric]) for metric in METRICS]
                quality_values = [float(value) for value in quality_vector]
                outcome = int(record["Y"])
            except (KeyError, TypeError, ValueError):
                skipped_invalid += 1
                continue
            if len(quality_values) != QUALITY_DIMENSIONS or outcome not in (0, 1):
                skipped_invalid += 1
                continue
            if clean and (
                not str(record.get("question") or "").strip()
                or response is None
                or not str(response).strip()
                or any(not math.isfinite(value) or not 0.0 <= value <= 1.0
                       for value in metric_values + quality_values)
            ):
                skipped_invalid += 1
                continue
            if clean and all(value == 0.0 for value in metric_values):
                skipped_invalid += 1
                continue
            records.append(record)
    if not records:
        raise ValueError("No complete judged records found.")
    if skipped_invalid and clean:
        print(
            f"Excluded {skipped_invalid} selected-model records that failed "
            "clean response, judgment, feature, or outcome validation."
        )
    records_by_prompt: dict[int, list[dict[str, Any]]] = {}
    for record in records:
        records_by_prompt.setdefault(int(record["query_id"]), []).append(record)
    duplicate_pairs = sum(
        len(prompt_records)
        - len({record["model"] for record in prompt_records})
        for prompt_records in records_by_prompt.values()
    )
    if duplicate_pairs:
        raise ValueError(
            f"Found {duplicate_pairs} duplicate clean prompt/model pairs; "
            "deduplicate the dataset before running the experiment."
        )
    return records


def load_prompt_ids(path: Path, selected_models: set[str]) -> list[int]:
    """Load prompt IDs before cleaning so the held-out set stays unchanged."""
    prompt_ids = set()
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"Line {line_number} is not an object.")
            if record.get("model") in selected_models and "query_id" in record:
                prompt_ids.add(int(record["query_id"]))
    if not prompt_ids:
        raise ValueError("No prompt IDs found for the selected models.")
    return sorted(prompt_ids)


def validate_dataset(
    records: list[dict[str, Any]], expected_models: list[str]
) -> tuple[list[str], list[int]]:
    models = expected_models
    prompt_ids = sorted({int(record["query_id"]) for record in records})
    missing_costs = [model for model in models if model not in ESTIMATED_COMPUTE]
    if missing_costs:
        raise ValueError(f"Missing estimated compute values for: {missing_costs}")
    return models, prompt_ids


def complete_prompt_ids(
    records: list[dict[str, Any]], models: list[str]
) -> list[int]:
    """Return prompts with one record for every selected routing action."""
    grouped: dict[int, set[str]] = {}
    for record in records:
        grouped.setdefault(int(record["query_id"]), set()).add(record["model"])
    return sorted(
        prompt_id
        for prompt_id, prompt_models in grouped.items()
        if prompt_models == set(models)
    )


def split_prompt_ids(
    prompt_ids: list[int],
    seed: int,
    test_prompt_count: int | None = None,
    validation_prompt_count: int = 0,
) -> tuple[list[int], list[int], list[int]]:
    shuffled = np.asarray(prompt_ids, dtype=int).copy()
    np.random.default_rng(seed).shuffle(shuffled)
    if test_prompt_count is None:
        test_prompt_count = len(shuffled) // 2
    if validation_prompt_count < 0:
        raise ValueError("validation_prompt_count must be non-negative.")
    if (
        test_prompt_count < 0
        or test_prompt_count + validation_prompt_count >= len(shuffled)
    ):
        raise ValueError(
            "The requested train/validation/test split must leave at least "
            f"one training prompt from {len(shuffled)} available prompts."
        )
    test_start = len(shuffled) - test_prompt_count
    validation_start = test_start - validation_prompt_count
    return (
        sorted(shuffled[:validation_start].tolist()),
        sorted(shuffled[validation_start:test_start].tolist()),
        sorted(shuffled[test_start:].tolist()),
    )


def make_features(
    records: list[dict[str, Any]],
    embeddings: np.ndarray,
    models: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model_index = {model: index for index, model in enumerate(models)}
    features = []
    targets = []
    query_ids = []
    model_indices = []
    outcomes = []
    for index, record in enumerate(records):
        one_hot = np.zeros(len(models), dtype=np.float32)
        model_id = model_index[record["model"]]
        one_hot[model_id] = 1.0
        features.append(np.concatenate([embeddings[index], one_hot]))
        targets.append([record["judge_metrics"][metric] for metric in METRICS])
        query_ids.append(int(record["query_id"]))
        model_indices.append(model_id)
        outcomes.append(int(record["Y"]))
    return (
        np.asarray(features, dtype=np.float32),
        np.asarray(targets, dtype=np.float32),
        np.asarray(query_ids, dtype=int),
        np.asarray(model_indices, dtype=int),
        np.asarray(outcomes, dtype=int),
    )


if nn is not None:

    class QualityPredictor(nn.Module):
        def __init__(
            self,
            input_size: int,
            hidden_size: int,
            hidden_size_2: int,
            output_size: int,
            dropout_first: float,
            dropout_second: float,
        ):
            super().__init__()
            self.network = nn.Sequential(
                nn.Linear(input_size, hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout_first),
                nn.Linear(hidden_size, hidden_size_2),
                nn.ReLU(),
                nn.Dropout(dropout_second),
                nn.Linear(hidden_size_2, output_size),
                nn.Sigmoid(),
            )

        def forward(self, features):
            return self.network(features)

else:

    class QualityPredictor:
        def __init__(self, *args, **kwargs):
            raise RuntimeError(
                "Training requires torch and sentence-transformers. "
                "Use --no-train-model with cached predictions instead."
            )


def train_model(
    features: np.ndarray,
    targets: np.ndarray,
    train_indices: np.ndarray,
    validation_indices: np.ndarray | None,
    args: argparse.Namespace,
    epochs: int | None = None,
) -> tuple[QualityPredictor, list[dict[str, float]]]:
    torch.set_num_threads(1)
    model = QualityPredictor(
        features.shape[1],
        args.hidden_size,
        args.hidden_size_2,
        len(METRICS),
        args.dropout_first,
        args.dropout_second,
    )
    optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=args.learning_rate,
    weight_decay=args.weight_decay,
    )
    loss_fn = nn.MSELoss()
    train_set = TensorDataset(
        torch.from_numpy(features[train_indices]),
        torch.from_numpy(targets[train_indices]),
    )
    loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    all_features = torch.from_numpy(features)
    all_targets = torch.from_numpy(targets)
    history = []
    for epoch in range(1, (epochs or args.epochs) + 1):
        model.train()
        train_losses = []
        for batch_features, batch_targets in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(batch_features), batch_targets)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.detach()))
        model.eval()
        if validation_indices is None:
            validation_loss = float("nan")
        else:
            with torch.no_grad():
                validation_loss = float(
                    loss_fn(
                        model(all_features[validation_indices]),
                        all_targets[validation_indices],
                    )
                )
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(train_losses)),
                "validation_loss": validation_loss,
            }
        )
    return model, history


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_test_prediction_errors(
    predictions: np.ndarray,
    targets: np.ndarray,
    model_indices: np.ndarray,
    test_row_indices: np.ndarray,
    models: list[str],
    output_dir: Path,
) -> list[dict[str, Any]]:
    feature_metrics = METRICS[:QUALITY_DIMENSIONS]
    rows = []
    for model_index, model in enumerate(models):
        selected_rows = test_row_indices[
            model_indices[test_row_indices] == model_index
        ]
        errors = predictions[selected_rows] - targets[selected_rows]
        for metric_index, metric in enumerate(feature_metrics):
            metric_errors = errors[:, metric_index]
            rows.append(
                {
                    "model": model,
                    "metric": metric,
                    "mae": float(np.mean(np.abs(metric_errors))),
                    "rmse": float(np.sqrt(np.mean(metric_errors**2))),
                }
            )
    write_rows(output_dir / "test_prediction_errors.csv", rows)

    metric_positions = np.arange(len(feature_metrics))
    bar_width = 0.8 / len(models)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), sharex=True)
    for model_index, model in enumerate(models):
        start = model_index * len(feature_metrics)
        model_rows = rows[start:start + len(feature_metrics)]
        offset = (model_index - (len(models) - 1) / 2) * bar_width
        for axis, metric in zip(axes, ("mae", "rmse"), strict=True):
            axis.bar(
                metric_positions + offset,
                [row[metric] for row in model_rows],
                width=bar_width,
                label=model,
            )
            axis.set_title(metric.upper())
            axis.set_ylabel("Prediction error")
            axis.grid(axis="y", alpha=0.25)
    for axis in axes:
        axis.set_xticks(metric_positions, feature_metrics, rotation=30, ha="right")
        axis.legend(fontsize="small")
    fig.suptitle("Neural prediction error on held-out test prompts")
    fig.tight_layout()
    fig.savefig(output_dir / "test_prediction_error_by_metric.png", dpi=160)
    plt.close(fig)
    return rows


def route(
    contexts: np.ndarray,
    actual_outcomes: np.ndarray,
    query_ids: list[int],
    models: list[str],
    compute_values: np.ndarray,
    router_module: Any,
    epsilon: float = 0.20,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    router_module.MODELS = models
    router_module.K = len(models)
    router_module.D = QUALITY_DIMENSIONS
    router_module.COSTS = compute_values / np.max(compute_values)
    learner = router_module.StreamingRouter(
        horizon=len(query_ids), epsilon=epsilon
    )
    rows = []
    for step, query_id in enumerate(query_ids):
        result = learner.step(contexts[step], actual_outcomes[step])
        selected = result["selected_action"]
        rows.append(
            {
                "step": step + 1,
                "query_id": query_id,
                "selected_model": models[selected],
                "selected_action": selected,
                "observed_satisfaction": int(actual_outcomes[step, selected]),
                "cost": result["cost"],
                "lambda": result["lambda"],
            }
        )
        for dimension, value in enumerate(result["theta_hat"]):
            rows[-1][f"theta_hat_{dimension}"] = float(value)
        for action, value in enumerate(result["ucbs"]):
            rows[-1][f"ucb_{models[action]}"] = float(value)
        for dimension, value in enumerate(contexts[step, selected]):
            rows[-1][f"selected_x_{dimension}"] = float(value)
    return learner.summarize(), rows


def oracle_actions(
    outcomes: np.ndarray, costs: np.ndarray
) -> np.ndarray:
    """Choose the cheapest action among the highest-satisfaction actions."""
    actions = []
    for prompt_outcomes in outcomes:
        best_satisfaction = np.max(prompt_outcomes)
        candidates = np.flatnonzero(prompt_outcomes == best_satisfaction)
        actions.append(int(candidates[np.argmin(costs[candidates])]))
    return np.asarray(actions, dtype=int)


def calculate_regret(
    rows: list[dict[str, Any]],
    outcomes: np.ndarray,
    costs: np.ndarray,
    epsilon: float,
) -> dict[str, float]:
    selected = np.asarray([row["selected_action"] for row in rows], dtype=int)
    steps = np.arange(len(rows))
    oracle = oracle_actions(outcomes, costs)
    selected_satisfaction = outcomes[steps, selected]
    oracle_satisfaction = outcomes[steps, oracle]
    selected_cost = costs[selected]
    oracle_cost = costs[oracle]
    required_satisfaction = 1.0 - epsilon
    return {
        "realized_epsilon": float(1.0 - np.mean(selected_satisfaction)),
        "realized_delta": float(
            np.mean(np.maximum(0.0, required_satisfaction - selected_satisfaction))
        ),
        "satisfaction_exceeded_rate": float(
            np.mean(selected_satisfaction > required_satisfaction)
        ),
        "oracle_satisfaction": float(np.mean(oracle_satisfaction)),
        "satisfaction_regret": float(
            np.sum(oracle_satisfaction - selected_satisfaction)
        ),
        "mean_satisfaction_regret": float(
            np.mean(oracle_satisfaction - selected_satisfaction)
        ),
        "cost_regret": float(np.sum(selected_cost - oracle_cost)),
        "mean_cost_regret": float(np.mean(selected_cost - oracle_cost)),
        "oracle_action_match_rate": float(np.mean(selected == oracle)),
    }


def run_epsilon_comparison(
    true_contexts: np.ndarray,
    predicted_contexts: np.ndarray,
    outcomes: np.ndarray,
    query_ids: list[int],
    models: list[str],
    compute_values: np.ndarray,
    router_module: Any,
    epsilon_values: list[float],
) -> list[dict[str, Any]]:
    rows = []
    normalized_costs = compute_values / np.max(compute_values)
    for epsilon in epsilon_values:
        true_summary, true_steps = route(
            true_contexts,
            outcomes,
            query_ids,
            models,
            compute_values,
            router_module,
            epsilon=epsilon,
        )
        predicted_summary, predicted_steps = route(
            predicted_contexts,
            outcomes,
            query_ids,
            models,
            compute_values,
            router_module,
            epsilon=epsilon,
        )
        router_module.MODELS = models
        router_module.K = len(models)
        router_module.D = QUALITY_DIMENSIONS
        router_module.COSTS = compute_values / np.max(compute_values)
        true_replay_summary = router_module.summarize_replays(
            router_module.run_replays(
                X=true_contexts,
                Y=outcomes,
                epsilon=epsilon,
                delta=router_module.DELTA,
                n_trials=router_module.N_TRIALS,
            )
        )
        predicted_replay_summary = router_module.summarize_replays(
            router_module.run_replays(
                X=predicted_contexts,
                Y=outcomes,
                epsilon=epsilon,
                delta=router_module.DELTA,
                n_trials=router_module.N_TRIALS,
            )
        )
        true_metrics = calculate_regret(
            true_steps, outcomes, normalized_costs, epsilon
        )
        predicted_metrics = calculate_regret(
            predicted_steps, outcomes, normalized_costs, epsilon
        )
        for case_name, summary, replay_summary, metrics in [
            ("true_judged", true_summary, true_replay_summary, true_metrics),
            (
                "neural_predicted",
                predicted_summary,
                predicted_replay_summary,
                predicted_metrics,
            ),
        ]:
            row = {
                "epsilon": epsilon,
                "required_satisfaction": 1.0 - epsilon,
                "case": case_name,
                "avg_satisfaction": summary["avg_satisfaction"],
                "realized_epsilon": 1.0 - summary["avg_satisfaction"],
                "realized_delta": max(
                    0.0, (1.0 - epsilon) - summary["avg_satisfaction"]
                ),
                "avg_cost": summary["avg_cost"],
                "constraint_satisfied": summary["constraint_satisfied"],
                "constraint_gap": max(
                    0.0, (1.0 - epsilon) - summary["avg_satisfaction"]
                ),
                **metrics,
                "constraint_probability": replay_summary[
                    "constraint_probability"
                ],
                "satisfaction_exceeded_rate": replay_summary[
                    "constraint_probability"
                ],
            }
            rows.append(row)

        true_row = rows[-2]
        predicted_row = rows[-1]
        rows.append(
            {
                "epsilon": epsilon,
                "required_satisfaction": 1.0 - epsilon,
                "case": "neural_minus_true",
                "avg_satisfaction": predicted_row["avg_satisfaction"]
                - true_row["avg_satisfaction"],
                "realized_epsilon": predicted_row["realized_epsilon"]
                - true_row["realized_epsilon"],
                "realized_delta": predicted_row["realized_delta"]
                - true_row["realized_delta"],
                "avg_cost": predicted_row["avg_cost"] - true_row["avg_cost"],
                "constraint_satisfied": None,
                "constraint_gap": predicted_row["constraint_gap"]
                - true_row["constraint_gap"],
                "satisfaction_regret": predicted_row["satisfaction_regret"]
                - true_row["satisfaction_regret"],
                "mean_satisfaction_regret": predicted_row[
                    "mean_satisfaction_regret"
                ]
                - true_row["mean_satisfaction_regret"],
                "cost_regret": predicted_row["cost_regret"]
                - true_row["cost_regret"],
                "mean_cost_regret": predicted_row["mean_cost_regret"]
                - true_row["mean_cost_regret"],
                "oracle_satisfaction": None,
                "oracle_action_match_rate": predicted_row[
                    "oracle_action_match_rate"
                ]
                - true_row["oracle_action_match_rate"],
                "satisfaction_exceeded_rate": predicted_row[
                    "satisfaction_exceeded_rate"
                ]
                - true_row["satisfaction_exceeded_rate"],
            }
        )
    return rows


def plot_epsilon_comparison(rows: list[dict[str, Any]], output_dir: Path) -> None:
    frame = [row for row in rows if row["case"] != "neural_minus_true"]
    metrics = [
        ("avg_satisfaction", "Satisfaction"),
        ("satisfaction_regret", "Cumulative satisfaction regret"),
        ("realized_delta", "Realized delta"),
        (
            "satisfaction_exceeded_rate",
            "Trials with average satisfaction > 1 - epsilon (%)",
        ),
        ("avg_cost", "Average normalized cost"),
    ]
    for metric, label in metrics:
        plt.figure(figsize=(8, 5))
        for case in ("true_judged", "neural_predicted"):
            subset = [row for row in frame if row["case"] == case]
            plt.plot(
                [row["epsilon"] for row in subset],
                [
                    100.0 * row[metric]
                    if metric == "satisfaction_exceeded_rate"
                    else row[metric]
                    for row in subset
                ],
                marker="o",
                label=case.replace("_", " "),
            )
        plt.xlabel("Target epsilon")
        plt.ylabel(label)
        plt.title(f"{label} vs epsilon")
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / f"{metric}_vs_epsilon.png", dpi=160)
        plt.close()


def plot_merged_epsilon_comparison(
    rows: list[dict[str, Any]], output_dir: Path
) -> None:
    """Plot metrics that require the shared top-level epsilon comparison."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for metric, ylabel, filename, scale in [
        (
            "realized_delta",
            "Realized delta",
            "merged_poc_realized_delta_vs_epsilon.png",
            1.0,
        ),
        (
            "satisfaction_exceeded_rate",
            "Satisfaction > 1 - epsilon (%)",
            "merged_poc_satisfaction_exceeded_rate_vs_epsilon.png",
            100.0,
        ),
    ]:
        plt.figure(figsize=(8, 5))
        for case, label in (
            ("true_judged", "Actual judged x"),
            ("neural_predicted", "Neural predicted x"),
        ):
            subset = [row for row in rows if row["case"] == case]
            plt.plot(
                [float(row["epsilon"]) for row in subset],
                [scale * float(row[metric]) for row in subset],
                marker="o",
                linewidth=2,
                label=label,
            )
        plt.xlabel("Epsilon")
        plt.ylabel(ylabel)
        plt.title(f"{ylabel} comparison")
        plt.xticks(sorted({float(row["epsilon"]) for row in rows}))
        plt.grid(alpha=0.25)
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / filename, dpi=300, bbox_inches="tight")
        plt.close()


def write_poc_compatible_case(
    contexts: np.ndarray,
    outcomes: np.ndarray,
    query_ids: list[int],
    models: list[str],
    compute_values: np.ndarray,
    router_module: Any,
    output_dir: Path,
    epsilon: float,
    context_source: str,
    n_trials: int = 100,
) -> None:
    """Write the same standard artifacts as src/poc_results_1000."""
    output_dir.mkdir(parents=True, exist_ok=True)
    router_module.MODELS = models
    router_module.K = len(models)
    router_module.D = QUALITY_DIMENSIONS
    router_module.COMPUTE_VALUES = compute_values
    router_module.COSTS = compute_values / np.max(compute_values)
    router_module.OUTPUT_DIR = output_dir
    router_module.N_TRIALS = n_trials

    learner = router_module.StreamingRouter(
        horizon=len(query_ids), epsilon=epsilon
    )
    streaming_rows = []
    for step, query_id in enumerate(query_ids):
        result = learner.step(contexts[step], outcomes[step])
        selected = result["selected_action"]
        row = {
            "step": step + 1,
            "query_id": query_id,
            "selected_action": selected,
            "selected_model": models[selected],
            "observed_satisfaction": result["observed_y"],
            "selected_model_compute": float(compute_values[selected]),
            "normalized_cost": result["cost"],
            "lambda": result["lambda"],
        }
        for action, model in enumerate(models):
            row[f"ucb_{model}"] = float(result["ucbs"][action])
        streaming_rows.append(row)

    summary = learner.summarize()
    default_row = {
        "trial": 0,
        "avg_satisfaction": summary["avg_satisfaction"],
        "avg_cost": summary["avg_cost"],
        "required_satisfaction": 1.0 - epsilon,
        "constraint_satisfied": summary["constraint_satisfied"],
    }
    for action, model in enumerate(models):
        default_row[f"usage_{model}"] = summary["usage_frequency"][action]
    write_rows(output_dir / "poc_default_trials.csv", [default_row])
    write_rows(output_dir / "poc_streaming_steps.csv", streaming_rows)

    epsilon_df = router_module.run_epsilon_sweep(
        X=contexts,
        Y=outcomes,
    )
    router_module.plot_main_poc_figures(
        epsilon_df[
            epsilon_df["epsilon"].to_numpy(dtype=float) >= 0.10
        ]
    )
    epsilon_df.to_csv(output_dir / "poc_epsilon_sweep.csv", index=False)
    with (output_dir / "poc_config.json").open("w", encoding="utf-8") as stream:
        json.dump(
            {
                "models": models,
                "compute_values": compute_values.tolist(),
                "costs": (compute_values / np.max(compute_values)).tolist(),
                "D": QUALITY_DIMENSIONS,
                "epsilon": epsilon,
                "delta": router_module.DELTA,
                "epsilon_sweep": [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40],
                "T": len(query_ids),
                "N_TRIALS": n_trials,
                "nu": router_module.NU,
                "eta_rule": (
                    "eta = C_eta / sqrt(T)"
                ),
                "rho_rule": "rho = C_rho / sqrt(T)",
                "alpha_scale": router_module.ALPHA_SCALE,
                "eta_multiplier": router_module.ETA_MULTIPLIER,
                "rho_multiplier": router_module.RHO_MULTIPLIER,
                "alpha_scale_multiplier": router_module.ALPHA_SCALE_MULTIPLIER,
                "alpha_formula": (
                    "ALPHA_SCALE * compute_theoretical_alpha(t)"
                ),
                "beta": router_module.BETA,
                "zeta": router_module.ZETA,
                "gamma": None,
                "gamma_note": (
                    "Not used by the judged-data router; gamma=0.02 only "
                    "belongs to the synthetic theta_star generator."
                ),
                "satisfaction_feedback": (
                    "shared Y ~ Bernoulli(sigmoid(theta_star.T @ true_x))"
                ),
                "theta_star": (
                    router_module.THETA_STAR * args.theta_scale
                ).tolist(),
                "theta_scale": args.theta_scale,
                "outcome_seed": None,
                "context_source": context_source,
                "context_normalization": "x = raw_quality_vector / sqrt(D)",
                "fallback": False,
                "main_figures": [
                    "poc_cost_vs_epsilon.png",
                    "poc_satisfaction_vs_epsilon.png",
                    "poc_model_selection_vs_epsilon.png",
                ],
            },
            stream,
            indent=2,
        )


def load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_merged_poc_comparison(
    actual_dir: Path,
    predicted_dir: Path,
    output_dir: Path,
    models: list[str],
) -> None:
    """Overlay the standard POC plots for both context sources."""
    output_dir.mkdir(parents=True, exist_ok=True)
    actual = [
        row
        for row in load_csv_rows(actual_dir / "poc_epsilon_sweep.csv")
        if float(row["epsilon"]) >= 0.10
    ]
    predicted = [
        row
        for row in load_csv_rows(predicted_dir / "poc_epsilon_sweep.csv")
        if float(row["epsilon"]) >= 0.10
    ]
    merged = []
    for case, rows in (("actual_judged", actual), ("neural_predicted", predicted)):
        for row in rows:
            merged.append({"case": case, **row})
    write_rows(output_dir / "merged_poc_epsilon_sweep.csv", merged)

    def values(rows: list[dict[str, str]], key: str) -> tuple[list[float], list[float]]:
        return (
            [float(row["epsilon"]) for row in rows],
            [float(row[key]) for row in rows],
        )

    for metric, ylabel, filename in [
        ("mean_cost", "Average cost", "merged_poc_cost_vs_epsilon.png"),
        ("mean_satisfaction", "Satisfaction", "merged_poc_satisfaction_vs_epsilon.png"),
    ]:
        plt.figure(figsize=(8, 5))
        for label, rows in (("Actual judged x", actual), ("Neural predicted x", predicted)):
            x, y = values(rows, metric)
            plt.plot(x, y, marker="o", linewidth=2, label=label)
        if metric == "mean_satisfaction":
            x, y = values(actual, "required_satisfaction")
            plt.plot(x, y, "k--", linewidth=1.5, label="Required 1-epsilon")
            plt.ylim(0, 1.05)
        plt.xlabel("Epsilon")
        plt.ylabel(ylabel)
        plt.title(f"{ylabel} comparison")
        plt.xticks([float(row["epsilon"]) for row in actual])
        plt.grid(alpha=0.25)
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / filename, dpi=300, bbox_inches="tight")
        plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(18, 7), sharey=True)
    x = np.arange(len(actual))
    for axis, title, rows in zip(
        axes,
        ("Actual judged x", "Neural predicted x"),
        (actual, predicted),
    ):
        bottom = np.zeros(len(rows))
        for model in models:
            column = f"usage_{model}"
            values_array = np.asarray([float(row[column]) for row in rows]) * 100
            axis.bar(x, values_array, bottom=bottom, label=model, width=0.65)
            bottom += values_array
        axis.set_title(title)
        axis.set_xlabel("Epsilon")
        axis.set_xticks(x)
        axis.set_xticklabels([f"{float(row['epsilon']):.2f}" for row in rows])
        axis.set_ylim(0, 100)
        axis.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Model selection proportion (%)")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
    fig.suptitle("Model selection comparison")
    fig.tight_layout()
    fig.savefig(
        output_dir / "merged_poc_model_selection_vs_epsilon.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    actual_default = load_csv_rows(actual_dir / "poc_default_trials.csv")[0]
    predicted_default = load_csv_rows(predicted_dir / "poc_default_trials.csv")[0]
    write_rows(
        output_dir / "merged_poc_default_trials.csv",
        [
            {"case": "actual_judged", **actual_default},
            {"case": "neural_predicted", **predicted_default},
        ],
    )


def plot_training(history: list[dict[str, Any]], output: Path) -> None:
    frame = np.asarray(
        [[row["epoch"], row["train_loss"], row["validation_loss"]] for row in history]
    )
    plt.figure(figsize=(8, 5))
    plt.plot(frame[:, 0], frame[:, 1], label="train MSE")
    if not np.all(np.isnan(frame[:, 2])):
        plt.plot(frame[:, 0], frame[:, 2], label="validation MSE")
    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.title("Neural judge-vector training performance")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output, dpi=160)
    plt.close()


def plot_comparison(
    true_rows: list[dict[str, Any]],
    predicted_rows: list[dict[str, Any]],
    output: Path,
) -> None:
    true_cumulative = np.cumsum([row["observed_satisfaction"] for row in true_rows])
    predicted_cumulative = np.cumsum(
        [row["observed_satisfaction"] for row in predicted_rows]
    )
    plt.figure(figsize=(9, 5))
    plt.plot(true_cumulative / np.arange(1, len(true_rows) + 1), label="true judged vector")
    plt.plot(
        predicted_cumulative / np.arange(1, len(predicted_rows) + 1),
        label="neural predicted vector",
    )
    plt.xlabel("Test prompt")
    plt.ylabel("Cumulative satisfaction")
    plt.title("Routing comparison on held-out prompts")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output, dpi=160)
    plt.close()


def generate_sigmoid_outcomes(
    true_contexts: np.ndarray,
    theta_star: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate shared Bernoulli feedback from sigmoid(theta_star.T @ x)."""
    theta = np.asarray(theta_star, dtype=np.float64)
    if theta.shape != (QUALITY_DIMENSIONS,):
        raise ValueError(f"Expected theta_star shape {(QUALITY_DIMENSIONS,)}, got {theta.shape}.")
    logits = np.einsum("tkd,d->tk", true_contexts, theta)
    probabilities = 1.0 / (1.0 + np.exp(-logits))
    uniforms = np.random.default_rng(seed).random(probabilities.shape)
    return (uniforms < probabilities).astype(int), probabilities.astype(np.float32)


def run_paper_studies_with_predictions(
    args: argparse.Namespace,
    records: list[dict[str, Any]],
    models: list[str],
    test_prompts: list[int],
    test_records: list[dict[str, Any]],
    predictions: np.ndarray,
) -> None:
    if predictions.shape != (len(test_records), len(METRICS)):
        raise ValueError(
            f"Expected test predictions with shape "
            f"({len(test_records)}, {len(METRICS)}), got {predictions.shape}."
        )
    from empirical_studies import run_empirical_studies

    sys.path.insert(0, str(SRC))
    import compare_llms as router_module

    predicted_metrics = {
        (int(record["query_id"]), record["model"]): prediction.astype(float).tolist()
        for record, prediction in zip(test_records, predictions, strict=True)
    }
    run_empirical_studies(
        records=records,
        test_prompt_ids=test_prompts,
        models=models,
        predicted_metrics=predicted_metrics,
        estimated_compute=ESTIMATED_COMPUTE,
        output_dir=args.output_dir / "paper_studies",
        seed=args.seed + 90000,
        outcome_generator=generate_sigmoid_outcomes,
        theta_star=router_module.THETA_STAR * args.theta_scale,
        outcome_seed=args.seed + 70000,
        trials=args.study_trials,
        horizon_only=args.horizon_only,
        multi_user_only=args.multi_user_only,
        neural_predicted_only=args.neural_predicted_only,
    )


def run_cached_routing(
    args: argparse.Namespace,
    records: list[dict[str, Any]],
    models: list[str],
    prompt_ids: list[int],
    train_prompts: list[int],
    validation_prompts: list[int],
    test_prompts: list[int],
    routing_test_prompts: list[int],
) -> None:
    """Run routing using a previously saved test prediction array."""
    prediction_path = args.predictions or args.output_dir / "test_predictions.npy"
    if not prediction_path.exists():
        raise FileNotFoundError(
            f"Cached predictions not found at {prediction_path}. "
            "Run once with --train-model or pass --predictions."
        )
    cached_split_path = prediction_path.with_name("data_split.json")
    cached_split = {}
    if cached_split_path.exists():
        with cached_split_path.open(encoding="utf-8") as stream:
            cached_split = json.load(stream)
        if (
            cached_split.get("test_prompt_ids") is not None
            and cached_split["test_prompt_ids"] != test_prompts
        ):
            raise ValueError(
                "Cached prediction test prompt IDs do not match the requested "
                "seed and split sizes."
            )
    cached_models = cached_split.get("models")
    cached_study_config_path = (
        prediction_path.parent / "paper_studies" / "empirical_studies_config.json"
    )
    if cached_models is None and cached_study_config_path.exists():
        with cached_study_config_path.open(encoding="utf-8") as stream:
            cached_models = json.load(stream).get("models")
    if cached_models is not None and cached_models != models:
        raise ValueError(
            "Cached prediction model order does not match --models."
        )
    cached_epoch_selection = cached_split.get("epoch_selection")
    if (
        cached_epoch_selection is None
        and prediction_path.with_name("cross_validation_summary.csv").exists()
    ):
        cached_epoch_selection = "median_best_epoch_from_cross_validation"
    cached_predictions = np.asarray(np.load(prediction_path), dtype=np.float32)
    test_records = [
        record for record in records if int(record["query_id"]) in set(test_prompts)
    ]
    if cached_predictions.shape != (len(test_records), len(METRICS)):
        raise ValueError(
            f"Expected cached predictions with shape "
            f"({len(test_records)}, {len(METRICS)}), got "
            f"{cached_predictions.shape}."
        )
    split_metadata = {
        "seed": args.seed,
        "sampling": "random prompt-level permutation via numpy.default_rng(seed)",
        "complete_prompt_population": len(train_prompts)
        + len(validation_prompts)
        + len(test_prompts),
        "train_prompt_ids": train_prompts,
        "validation_prompt_ids": validation_prompts,
        "test_prompt_ids": test_prompts,
        "models": models,
        "prediction_source": str(prediction_path),
        "epoch_selection": cached_epoch_selection,
    }
    with (args.output_dir / "data_split.json").open(
        "w", encoding="utf-8"
    ) as stream:
        json.dump(split_metadata, stream, indent=2)
    if args.paper_studies:
        cached_targets = np.asarray(
            [
                [record["judge_metrics"][metric] for metric in METRICS]
                for record in test_records
            ],
            dtype=np.float32,
        )
        cached_model_indices = np.asarray(
            [models.index(record["model"]) for record in test_records],
            dtype=int,
        )
        write_test_prediction_errors(
            cached_predictions,
            cached_targets,
            cached_model_indices,
            np.arange(len(test_records)),
            models,
            args.output_dir,
        )
        run_paper_studies_with_predictions(
            args,
            records,
            models,
            test_prompts,
            test_records,
            cached_predictions,
        )
        return

    model_index = {model: index for index, model in enumerate(models)}
    per_model_test_metrics = {}
    for model in models:
        model_rows = [
            index
            for index, record in enumerate(test_records)
            if record["model"] == model
        ]
        targets = np.asarray(
            [
                [record["judge_metrics"][metric] for metric in METRICS]
                for record in test_records
            ],
            dtype=np.float32,
        )
        errors = cached_predictions[model_rows] - targets[model_rows]
        per_model_test_metrics[model] = {
            "mse": float(np.mean(errors**2)),
            "mae": float(np.mean(np.abs(errors))),
        }
        print(
            f"Test metrics | {model}: "
            f"MSE={per_model_test_metrics[model]['mse']:.6f}, "
            f"MAE={per_model_test_metrics[model]['mae']:.6f}"
        )

    grouped: dict[int, list[tuple[int, dict[str, Any], np.ndarray]]] = {}
    test_position = 0
    for record in records:
        query_id = int(record["query_id"])
        if query_id not in set(test_prompts):
            continue
        one_hot = np.zeros(len(models), dtype=np.float32)
        one_hot[model_index[record["model"]]] = 1.0
        grouped.setdefault(query_id, []).append(
            (
                model_index[record["model"]],
                record,
                cached_predictions[test_position],
            )
        )
        test_position += 1

    test_order = sorted(routing_test_prompts)
    true_contexts = []
    predicted_contexts = []
    for query_id in test_order:
        rows = sorted(grouped[query_id], key=lambda item: item[0])
        true_contexts.append(
            np.asarray([row[1]["quality_vector"] for row in rows], dtype=np.float32)
        )
        predicted_contexts.append(
            np.asarray([row[2][:QUALITY_DIMENSIONS] for row in rows], dtype=np.float32)
        )

    true_contexts_array = np.asarray(true_contexts, dtype=np.float32)
    predicted_contexts_array = np.asarray(predicted_contexts, dtype=np.float32)
    sys.path.insert(0, str(SRC))
    import compare_llms as router_module
    actual_outcomes_array, outcome_probabilities = generate_sigmoid_outcomes(
        true_contexts_array / np.sqrt(QUALITY_DIMENSIONS),
        router_module.THETA_STAR * args.theta_scale,
        args.seed + 70000,
    )

    compute_values = np.asarray([ESTIMATED_COMPUTE[model] for model in models])
    true_summary, true_rows = route(
        true_contexts_array / np.sqrt(QUALITY_DIMENSIONS),
        actual_outcomes_array,
        test_order,
        models,
        compute_values,
        router_module,
    )
    predicted_summary, predicted_rows = route(
        predicted_contexts_array / np.sqrt(QUALITY_DIMENSIONS),
        actual_outcomes_array,
        test_order,
        models,
        compute_values,
        router_module,
    )
    write_rows(args.output_dir / "routing_true_judged_steps.csv", true_rows)
    write_rows(args.output_dir / "routing_neural_predicted_steps.csv", predicted_rows)
    plot_comparison(
        true_rows, predicted_rows, args.output_dir / "routing_satisfaction_comparison.png"
    )
    write_poc_compatible_case(
        true_contexts_array / np.sqrt(QUALITY_DIMENSIONS),
        actual_outcomes_array,
        test_order,
        models,
        compute_values,
        router_module,
        args.output_dir / "actual_judged" / "poc_results_1000",
        epsilon=0.20,
        context_source="actual judge quality_vector",
    )
    write_poc_compatible_case(
        predicted_contexts_array / np.sqrt(QUALITY_DIMENSIONS),
        actual_outcomes_array,
        test_order,
        models,
        compute_values,
        router_module,
        args.output_dir / "neural_predicted" / "poc_results_1000",
        epsilon=0.20,
        context_source="cached neural predicted quality_vector",
    )
    write_merged_poc_comparison(
        args.output_dir / "actual_judged" / "poc_results_1000",
        args.output_dir / "neural_predicted" / "poc_results_1000",
        args.output_dir / "merged_poc_results_1000",
        models,
    )
    epsilon_values = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
    epsilon_rows = run_epsilon_comparison(
        true_contexts_array / np.sqrt(QUALITY_DIMENSIONS),
        predicted_contexts_array / np.sqrt(QUALITY_DIMENSIONS),
        actual_outcomes_array,
        test_order,
        models,
        compute_values,
        router_module,
        epsilon_values,
    )
    write_rows(args.output_dir / "epsilon_comparison.csv", epsilon_rows)
    plot_epsilon_comparison(epsilon_rows, args.output_dir)
    plot_merged_epsilon_comparison(
        epsilon_rows, args.output_dir / "merged_poc_results_1000"
    )
    with (args.output_dir / "comparison.json").open("w", encoding="utf-8") as stream:
        json.dump(
            {
                "mode": "cached_predictions",
                "predictions": str(prediction_path),
                "outcome_model": "Bernoulli(sigmoid(theta_star.T @ true_x))",
                "theta_star": (router_module.THETA_STAR * args.theta_scale).tolist(),
                "theta_scale": args.theta_scale,
                "mean_outcome_probability": float(np.mean(outcome_probabilities)),
                "true_judged_vectors": {
                    "avg_satisfaction": true_summary["avg_satisfaction"],
                    "avg_cost": true_summary["avg_cost"],
                },
                "neural_predicted_vectors": {
                    "avg_satisfaction": predicted_summary["avg_satisfaction"],
                    "avg_cost": predicted_summary["avg_cost"],
                },
                "neural_prediction_test_metrics_by_model": per_model_test_metrics,
            },
            stream,
            indent=2,
        )
    print(f"Loaded cached predictions from {prediction_path}")
    print(json.dumps(json.loads((args.output_dir / "comparison.json").read_text()), indent=2))


def main() -> None:
    args = parse_args()
    if args.cv_folds < 2:
        raise ValueError("--cv-folds must be at least 2")
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(SRC))
    import compare_llms as router_module

    if args.alpha_scale is not None:
        if args.alpha_scale <= 0:
            raise ValueError("--alpha-scale must be greater than zero.")
        router_module.ALPHA_SCALE = args.alpha_scale
    router_module.ETA_MULTIPLIER = args.eta_multiplier
    router_module.RHO_MULTIPLIER = args.rho_multiplier
    router_module.ALPHA_SCALE_MULTIPLIER = args.alpha_scale_multiplier
    selected_models = set(args.models)
    prompt_ids = load_prompt_ids(args.dataset, selected_models)
    records = load_records(args.dataset, selected_models, clean=not args.no_cleaning)
    models, _ = validate_dataset(records, args.models)
    complete_prompt_population = complete_prompt_ids(records, models)
    train_prompts, validation_prompts, test_prompts = split_prompt_ids(
        complete_prompt_population,
        args.seed,
        args.test_prompts,
        args.validation_prompts,
    )
    routing_test_prompts = [
        prompt_id
        for prompt_id in test_prompts
        if prompt_id in set(complete_prompt_ids(records, models))
    ]
    if not routing_test_prompts:
        raise ValueError(
            "The held-out prompts contain no complete selected-model groups for "
            "routing evaluation."
        )
    test_set = set(test_prompts)
    test_records = [record for record in records if record["query_id"] in test_set]

    print(
        f"Loaded {len(prompt_ids)} source prompts and {len(models)} models; "
        f"{len(complete_prompt_population)} prompts have every selected model."
    )
    print(
        f"Random split: {len(train_prompts)} train, "
        f"{len(validation_prompts)} validation, {len(test_prompts)} test prompts."
    )
    print(
        f"Routing evaluation uses {len(routing_test_prompts)} held-out prompts "
        "with all selected models."
    )
    print(f"Models: {', '.join(models)}")
    if not args.train_model:
        run_cached_routing(
            args,
            records,
            models,
            prompt_ids,
            train_prompts,
            validation_prompts,
            test_prompts,
            routing_test_prompts,
        )
        return

    if torch is None or SentenceTransformer is None:
        raise RuntimeError(
            "Training requires torch and sentence-transformers. "
            "Install the experiment requirements or use --no-train-model "
            "with cached predictions."
        )
    encoder = SentenceTransformer(args.encoder)
    cache_path = args.output_dir / "prompt_embeddings.npy"
    texts = [record["question"] for record in records]
    if cache_path.exists() and len(np.load(cache_path, mmap_mode="r")) == len(records):
        embeddings = np.load(cache_path)
        print(f"Loaded cached embeddings from {cache_path}")
    else:
        embeddings = encoder.encode(
            texts,
            batch_size=64,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)
        np.save(cache_path, embeddings)
        print(f"Saved embeddings to {cache_path}")

    features, targets, query_ids, model_indices, outcomes = make_features(
        records, embeddings, models
    )
    train_row_indices = np.flatnonzero(np.isin(query_ids, train_prompts))
    validation_row_indices = np.flatnonzero(
        np.isin(query_ids, validation_prompts)
    )
    test_row_indices = np.flatnonzero(np.isin(query_ids, test_prompts))

    if args.train_without_validation:
        print(
            "Training without validation: using all training prompts for "
            f"{args.epochs} epochs."
        )
        final_model, final_history = train_model(
            features,
            targets,
            train_row_indices,
            None,
            args,
            epochs=args.epochs,
        )
        final_epochs = args.epochs
    elif args.last_epoch:
        print(
            f"Using the last epoch: training on all {len(train_prompts)} "
            f"training prompts for {args.epochs} epochs."
        )
        torch.manual_seed(args.seed + 10000)
        final_model, final_history = train_model(
            features,
            targets,
            train_row_indices,
            validation_row_indices if validation_prompts else None,
            args,
            epochs=args.epochs,
        )
        final_epochs = args.epochs
    else:
        rng = np.random.default_rng(args.seed)
        fold_prompt_ids = np.asarray(train_prompts)
        rng.shuffle(fold_prompt_ids)
        folds = np.array_split(fold_prompt_ids, args.cv_folds)
        cv_history = []
        fold_summary = []
        for fold, fold_validation_prompts_array in enumerate(folds, 1):
            fold_validation_prompts = set(
                fold_validation_prompts_array.tolist()
            )
            validation_rows = np.asarray(
                [
                    index
                    for index in train_row_indices
                    if query_ids[index] in fold_validation_prompts
                ]
            )
            fold_train_rows = np.asarray(
                [
                    index
                    for index in train_row_indices
                    if query_ids[index] not in fold_validation_prompts
                ]
            )
            model, history = train_model(
                features, targets, fold_train_rows, validation_rows, args
            )
            for row in history:
                cv_history.append({"fold": fold, **row})
            best = min(history, key=lambda row: row["validation_loss"])
            fold_summary.append(
                {
                    "fold": fold,
                    "best_epoch": best["epoch"],
                    "best_validation_loss": best["validation_loss"],
                }
            )
            print(
                f"Fold {fold}/{args.cv_folds}: best epoch={best['epoch']}, "
                f"validation MSE={best['validation_loss']:.6f}"
            )
        write_rows(args.output_dir / "cross_validation_history.csv", cv_history)
        write_rows(args.output_dir / "cross_validation_summary.csv", fold_summary)
        plot_training(
            [
                {
                    "epoch": row["epoch"],
                    "train_loss": row["train_loss"],
                    "validation_loss": row["validation_loss"],
                }
                for row in cv_history
                if row["fold"] == 1
            ],
            args.output_dir / "training_performance_fold1.png",
        )

        final_epochs = max(1, int(np.median([row["best_epoch"] for row in fold_summary])))
        if validation_prompts:
            final_validation_rows = validation_row_indices
            final_train_rows = train_row_indices
        else:
            final_validation_prompts = set(train_prompts[::10])
            final_validation_rows = np.asarray(
                [
                    index
                    for index in train_row_indices
                    if query_ids[index] in final_validation_prompts
                ]
            )
            final_train_rows = np.asarray(
                [
                    index
                    for index in train_row_indices
                    if query_ids[index] not in final_validation_prompts
                ]
            )
        torch.manual_seed(args.seed + 10000)
        final_model, final_history = train_model(
            features,
            targets,
            final_train_rows,
            final_validation_rows,
            args,
            epochs=final_epochs,
        )
    write_rows(args.output_dir / "final_training_history.csv", final_history)
    plot_training(final_history, args.output_dir / "training_performance_final.png")

    final_model.eval()
    with torch.no_grad():
        predictions = final_model(torch.from_numpy(features)).numpy()
    per_model_train_metrics = {}
    per_model_validation_metrics = {}
    per_model_test_metrics = {}
    for model_index, model in enumerate(models):
        model_train_rows = train_row_indices[
            model_indices[train_row_indices] == model_index
        ]
        model_validation_rows = validation_row_indices[
            model_indices[validation_row_indices] == model_index
        ]
        model_test_rows = test_row_indices[
            model_indices[test_row_indices] == model_index
        ]
        train_errors = predictions[model_train_rows] - targets[model_train_rows]
        validation_errors = (
            predictions[model_validation_rows] - targets[model_validation_rows]
        )
        errors = predictions[model_test_rows] - targets[model_test_rows]
        per_model_train_metrics[model] = {
            "mse": float(np.mean(train_errors**2)),
            "mae": float(np.mean(np.abs(train_errors))),
        }
        per_model_validation_metrics[model] = {
            "mse": (
                float(np.mean(validation_errors**2))
                if len(validation_errors)
                else None
            ),
            "mae": (
                float(np.mean(np.abs(validation_errors)))
                if len(validation_errors)
                else None
            ),
        }
        per_model_test_metrics[model] = {
            "mse": float(np.mean(errors**2)),
            "mae": float(np.mean(np.abs(errors))),
        }
        print(
            f"Train metrics | {model}: "
            f"MSE={per_model_train_metrics[model]['mse']:.6f}, "
            f"MAE={per_model_train_metrics[model]['mae']:.6f}"
        )
        print(
            f"Test metrics | {model}: "
            f"MSE={per_model_test_metrics[model]['mse']:.6f}, "
            f"MAE={per_model_test_metrics[model]['mae']:.6f}"
        )
    test_prediction_error_rows = write_test_prediction_errors(
        predictions,
        targets,
        model_indices,
        test_row_indices,
        models,
        args.output_dir,
    )
    with (args.output_dir / "prediction_metrics.json").open(
        "w", encoding="utf-8"
    ) as stream:
        json.dump(
            {
                "train_by_model": per_model_train_metrics,
                "validation_by_model": per_model_validation_metrics,
                "test_by_model": per_model_test_metrics,
                "test_by_model_and_routing_feature": test_prediction_error_rows,
            },
            stream,
            indent=2,
        )
    np.save(args.output_dir / "test_predictions.npy", predictions[test_row_indices])
    with (args.output_dir / "data_split.json").open(
        "w", encoding="utf-8"
    ) as stream:
        json.dump(
            {
                "seed": args.seed,
                "sampling": "random prompt-level permutation via numpy.default_rng(seed)",
                "complete_prompt_population": len(complete_prompt_population),
                "models": models,
                "epoch_selection": (
                    "last_epoch"
                    if args.last_epoch or args.train_without_validation
                    else "median_best_epoch_from_cross_validation"
                ),
                "training_epochs": final_epochs,
                "train_prompt_ids": train_prompts,
                "validation_prompt_ids": validation_prompts,
                "test_prompt_ids": test_prompts,
            },
            stream,
            indent=2,
        )
    if args.paper_studies:
        run_paper_studies_with_predictions(
            args,
            records=records,
            models=models,
            test_prompts=test_prompts,
            test_records=test_records,
            predictions=predictions[test_row_indices],
        )
        return
    test_order = sorted(routing_test_prompts)
    test_order_indices = [
        np.flatnonzero(query_ids == query_id) for query_id in test_order
    ]
    true_contexts = []
    predicted_contexts = []
    for row_indices in test_order_indices:
        indices = row_indices.tolist()
        indices.sort(key=lambda index: int(np.argmax(features[index, -len(models) :])))
        true_contexts.append(targets[indices, :QUALITY_DIMENSIONS])
        predicted_contexts.append(predictions[indices, :QUALITY_DIMENSIONS])
    true_contexts_array = np.asarray(true_contexts, dtype=np.float32)
    predicted_contexts_array = np.asarray(predicted_contexts, dtype=np.float32)

    # The router expects contexts normalized by sqrt(D). Generate one shared
    # counterfactual Bernoulli outcome matrix from the true contexts.
    actual_outcomes_array, outcome_probabilities = generate_sigmoid_outcomes(
        true_contexts_array / np.sqrt(QUALITY_DIMENSIONS),
        router_module.THETA_STAR * args.theta_scale,
        args.seed + 70000,
    )
    compute_values = np.asarray([ESTIMATED_COMPUTE[model] for model in models])
    true_summary, true_rows = route(
        true_contexts_array / np.sqrt(QUALITY_DIMENSIONS),
        actual_outcomes_array,
        test_order,
        models,
        compute_values,
        router_module,
    )
    predicted_summary, predicted_rows = route(
        predicted_contexts_array / np.sqrt(QUALITY_DIMENSIONS),
        actual_outcomes_array,
        test_order,
        models,
        compute_values,
        router_module,
    )
    write_poc_compatible_case(
        true_contexts_array / np.sqrt(QUALITY_DIMENSIONS),
        actual_outcomes_array,
        test_order,
        models,
        compute_values,
        router_module,
        args.output_dir / "actual_judged" / "poc_results_1000",
        epsilon=0.20,
        context_source="actual judge quality_vector",
    )
    write_poc_compatible_case(
        predicted_contexts_array / np.sqrt(QUALITY_DIMENSIONS),
        actual_outcomes_array,
        test_order,
        models,
        compute_values,
        router_module,
        args.output_dir / "neural_predicted" / "poc_results_1000",
        epsilon=0.20,
        context_source="neural predicted quality_vector",
    )
    write_merged_poc_comparison(
        args.output_dir / "actual_judged" / "poc_results_1000",
        args.output_dir / "neural_predicted" / "poc_results_1000",
        args.output_dir / "merged_poc_results_1000",
        models,
    )
    epsilon_values = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
    epsilon_rows = run_epsilon_comparison(
        true_contexts_array / np.sqrt(QUALITY_DIMENSIONS),
        predicted_contexts_array / np.sqrt(QUALITY_DIMENSIONS),
        actual_outcomes_array,
        test_order,
        models,
        compute_values,
        router_module,
        epsilon_values,
    )
    write_rows(args.output_dir / "epsilon_comparison.csv", epsilon_rows)
    plot_epsilon_comparison(epsilon_rows, args.output_dir)
    plot_merged_epsilon_comparison(
        epsilon_rows, args.output_dir / "merged_poc_results_1000"
    )
    write_rows(args.output_dir / "routing_true_judged_steps.csv", true_rows)
    write_rows(args.output_dir / "routing_neural_predicted_steps.csv", predicted_rows)
    plot_comparison(
        true_rows, predicted_rows, args.output_dir / "routing_satisfaction_comparison.png"
    )

    comparison = {
        "true_judged_vectors": {
            "avg_satisfaction": true_summary["avg_satisfaction"],
            "avg_cost": true_summary["avg_cost"],
            "constraint_satisfied": true_summary["constraint_satisfied"],
            "usage_frequency": {
                model: float(value)
                for model, value in zip(models, true_summary["usage_frequency"])
            },
        },
        "neural_predicted_vectors": {
            "avg_satisfaction": predicted_summary["avg_satisfaction"],
            "avg_cost": predicted_summary["avg_cost"],
            "constraint_satisfied": predicted_summary["constraint_satisfied"],
            "usage_frequency": {
                model: float(value)
                for model, value in zip(models, predicted_summary["usage_frequency"])
            },
        },
        "neural_prediction_test_mse": float(
            np.mean((predictions[test_row_indices] - targets[test_row_indices]) ** 2)
        ),
        "neural_prediction_test_mae": float(
            np.mean(np.abs(predictions[test_row_indices] - targets[test_row_indices]))
        ),
        "neural_prediction_test_metrics_by_model": per_model_test_metrics,
        "neural_prediction_validation_metrics_by_model": per_model_validation_metrics,
        "neural_prediction_test_errors_by_model_and_metric": test_prediction_error_rows,
        "neural_prediction_train_mse": float(
            np.mean((predictions[train_row_indices] - targets[train_row_indices]) ** 2)
        ),
        "neural_prediction_train_mae": float(
            np.mean(
                np.abs(predictions[train_row_indices] - targets[train_row_indices])
            )
        ),
        "neural_prediction_train_metrics_by_model": per_model_train_metrics,
    }
    with (args.output_dir / "comparison.json").open("w", encoding="utf-8") as stream:
        json.dump(comparison, stream, indent=2)
    with (args.output_dir / "experiment_config.json").open("w", encoding="utf-8") as stream:
        json.dump(
            {
                "dataset": str(args.dataset),
                "no_cleaning": args.no_cleaning,
                "seed": args.seed,
                "train_prompts": len(train_prompts),
                "validation_prompts": len(validation_prompts),
                "test_prompts": len(test_prompts),
                "train_prompt_ids": train_prompts,
                "validation_prompt_ids": validation_prompts,
                "test_prompt_ids": test_prompts,
                "paper_studies": args.paper_studies,
                "paper_study_trials": args.study_trials if args.paper_studies else None,
                "cv_folds": args.cv_folds,
                "train_without_validation": args.train_without_validation,
                "training_epochs": final_epochs,
                "epoch_selection": (
                    "last_epoch"
                    if args.last_epoch or args.train_without_validation
                    else "median_best_epoch_from_cross_validation"
                ),
                "encoder": args.encoder,
                "embedding_input": "prompt only",
                "models": models,
                "estimated_compute_values": ESTIMATED_COMPUTE,
                "router": {
                    "D": QUALITY_DIMENSIONS,
                    "epsilon_default": router_module.EPSILON,
                    "delta": router_module.DELTA,
                    "nu": router_module.NU,
                    "eta_rule": (
                        "eta = C_eta / sqrt(T)"
                    ),
                    "rho_rule": "rho = C_rho / sqrt(T)",
                    "alpha_scale": router_module.ALPHA_SCALE,
                    "eta_multiplier": router_module.ETA_MULTIPLIER,
                    "rho_multiplier": router_module.RHO_MULTIPLIER,
                    "alpha_scale_multiplier": router_module.ALPHA_SCALE_MULTIPLIER,
                    "alpha_formula": (
                        "ALPHA_SCALE * compute_theoretical_alpha(t)"
                    ),
                    "beta": router_module.BETA,
                    "zeta": router_module.ZETA,
                    "gamma": None,
                    "gamma_note": (
                        "Not used by the judged-data router; gamma=0.02 only "
                        "belongs to the synthetic theta_star generator."
                    ),
                    "zeta": router_module.ZETA,
                    "n_trials": router_module.N_TRIALS,
                    "context_normalization": "raw_quality_vector / sqrt(D)",
                    "satisfaction_model": (
                        "Y ~ Bernoulli(sigmoid(theta_star.T @ true_x)); "
                        "true_x is the normalized judged quality vector"
                    ),
                    "theta_star": (
                        router_module.THETA_STAR * args.theta_scale
                    ).tolist(),
                    "theta_scale": args.theta_scale,
                    "outcome_seed": args.seed + 70000,
                },
                "final_epochs": final_epochs,
                "network": {
                    "input_features": int(features.shape[1]),
                    "hidden_size": args.hidden_size,
                    "hidden_size_2": args.hidden_size_2,
                    "output_metrics": len(METRICS),
                    "dropout_first": args.dropout_first,
                    "dropout_second": args.dropout_second,
                    "optimizer": "AdamW",
                    "weight_decay": args.weight_decay,
                },
                "metrics_predicted": METRICS,
                "epsilon_values": epsilon_values,
                "regret_definition": (
                    "oracle satisfaction minus selected satisfaction per prompt; "
                    "cost regret is selected normalized cost minus cheapest "
                    "highest-satisfaction oracle cost"
                ),
                "delta_definition": (
                    "max(0, required_satisfaction - realized_satisfaction)"
                ),
            },
            stream,
            indent=2,
        )
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
