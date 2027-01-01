"""Run paper-style algorithm comparisons and ablations on judged prompts."""

from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable

import matplotlib.pyplot as plt
import numpy as np


EPSILON_VALUES = (0.20, 0.23, 0.26, 0.29, 0.32)
ABLATION_EPSILON = 0.30
HORIZON_VALUES = (100, 200, 500, 750, 1000)
HORIZON_EPSILON = 0.20
MULTI_USER_COUNT = 5
MULTI_USER_EPSILON = 0.30
MODEL_SELECTION_PALETTE = (
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#D55E00",
    "#CC79A7",
)
METHOD_LABELS = {
    "ours": "Ours (contextual + safety margin)",
    "global_constrained": "Global constrained (SLARouter-style proxy)",
    "unconstrained_contextual": "Unconstrained contextual (BaRP-style proxy)",
    "expectation_primal_dual": "Expectation-constrained primal-dual",
}
ABLATION_CONFIGS = {
    "Ours": (True, True, True),
    "No-Queue": (True, False, True),
    "No-Rho": (True, True, False),
}


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty results file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _load_router(repo_root: Path, models: list[str], costs: np.ndarray) -> Any:
    src = repo_root / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    import compare_llms as router

    router.MODELS = models
    router.K = len(models)
    router.D = 6
    router.COSTS = costs / np.max(costs)
    return router


def _fit_logistic_mle(
    features: np.ndarray,
    outcomes: np.ndarray,
    dimension: int,
    beta: float,
    initial_theta: np.ndarray,
) -> np.ndarray:
    if len(outcomes) == 0:
        return np.zeros(dimension, dtype=float)

    def objective(theta: np.ndarray) -> float:
        logits = features @ theta
        negative_log_likelihood = np.sum(
            np.logaddexp(0.0, logits) - outcomes * logits
        )
        return float(
            negative_log_likelihood
            + 0.5 * beta * np.dot(theta, theta)
        )

    theta = initial_theta.copy()
    identity = np.eye(dimension)
    for _ in range(100):
        logits = features @ theta
        probabilities = np.exp(-np.logaddexp(0.0, -logits))
        gradient = features.T @ (probabilities - outcomes) + beta * theta
        if np.linalg.norm(gradient, ord=np.inf) <= 1e-6:
            return theta

        weights = probabilities * (1.0 - probabilities)
        hessian = features.T @ (features * weights[:, None]) + beta * identity
        direction = np.linalg.solve(hessian, gradient)
        current_objective = objective(theta)
        step_size = 1.0
        while step_size >= 2.0**-20:
            candidate = theta - step_size * direction
            if objective(candidate) <= current_objective:
                theta = candidate
                break
            step_size *= 0.5
        else:
            if np.linalg.norm(gradient, ord=np.inf) <= 1e-4:
                return theta
            raise RuntimeError(
                "Regularized logistic MLE line search failed with gradient "
                f"norm {np.linalg.norm(gradient, ord=np.inf):.3g}."
            )

    logits = features @ theta
    probabilities = np.exp(-np.logaddexp(0.0, -logits))
    gradient = features.T @ (probabilities - outcomes) + beta * theta
    if np.linalg.norm(gradient, ord=np.inf) > 1e-6:
        raise RuntimeError("Regularized logistic MLE did not converge.")
    return theta


def _study_trial(
    contexts: np.ndarray,
    outcomes: np.ndarray,
    query_order: np.ndarray,
    models: list[str],
    epsilon: float,
    router: Any,
    method: str,
    ablation: tuple[bool, bool, bool] | None = None,
) -> dict[str, Any]:
    horizon = len(query_order)
    eta = router.ETA_MULTIPLIER * router.compute_eta(horizon, epsilon)
    rho = router.RHO_MULTIPLIER * router.compute_rho(horizon)
    beta = router.BETA
    dimension = contexts.shape[-1]
    model_count = len(models)
    V = beta * np.eye(dimension)
    theta_hat = np.zeros(dimension)
    lam = 0.0
    observed_features: list[np.ndarray] = []
    observed_labels: list[float] = []
    successes = np.zeros(model_count, dtype=float)
    counts = np.zeros(model_count, dtype=int)
    selected_actions = []
    selected_outcomes = []
    selected_costs = []

    if ablation is not None:
        use_ucb, use_queue, use_rho = ablation
    else:
        use_ucb = True
        use_queue = method != "unconstrained_contextual"
        use_rho = method in ("ours", "global_constrained")

    for step, prompt_index in enumerate(query_order, start=1):
        x_t = contexts[prompt_index]
        V_inv = np.linalg.inv(V)
        if method == "global_constrained":
            ucbs = np.empty(model_count, dtype=float)
            for model_index in range(model_count):
                n = counts[model_index]
                if n == 0:
                    ucbs[model_index] = 1.0
                else:
                    mean = successes[model_index] / n
                    radius = math.sqrt(
                        math.log(2.0 * max(1, step) ** router.ZETA) / (2.0 * n)
                    )
                    ucbs[model_index] = min(1.0, mean + radius)
        else:
            logits = x_t @ theta_hat
            means = np.exp(-np.logaddexp(0.0, -logits))
            if use_ucb:
                alpha_t = router.compute_alpha_t(step)
                uncertainties = np.sqrt(
                    np.maximum(
                        0.0,
                        np.einsum("ki,ij,kj->k", x_t, V_inv, x_t),
                    )
                )
                ucbs = means + alpha_t * uncertainties
            else:
                ucbs = means

        if method == "unconstrained_contextual":
            multiplier = 1.0
        elif ablation is not None and not use_queue:
            multiplier = 1.0
        else:
            multiplier = lam

        action = int(np.argmin(router.COSTS - multiplier * ucbs))
        observed_y = int(outcomes[prompt_index, action])
        selected_actions.append(action)
        selected_outcomes.append(observed_y)
        selected_costs.append(float(router.COSTS[action]))

        if method in ("ours", "global_constrained", "expectation_primal_dual"):
            target = 1.0 - epsilon
            if use_rho:
                target += rho
            if ablation is None or use_queue:
                lam = max(0.0, lam + eta * (target - observed_y))

        if method == "global_constrained":
            counts[action] += 1
            successes[action] += observed_y
        else:
            x_selected = x_t[action]
            observed_features.append(x_selected.copy())
            observed_labels.append(float(observed_y))
            V += np.outer(x_selected, x_selected)
            theta_hat = _fit_logistic_mle(
                np.asarray(observed_features),
                np.asarray(observed_labels),
                dimension,
                beta,
                theta_hat,
            )

    selected = np.asarray(selected_actions, dtype=int)
    observed = np.asarray(selected_outcomes, dtype=float)
    selected_cost = np.asarray(selected_costs, dtype=float)
    return {
        "avg_satisfaction": float(np.mean(observed)),
        "avg_cost": float(np.mean(selected_cost)),
        "constraint_satisfied": bool(np.mean(observed) >= 1.0 - epsilon),
        "constraint_gap": float(max(0.0, 1.0 - epsilon - np.mean(observed))),
        **{
            f"usage_{model}": float(np.mean(selected == model_index))
            for model_index, model in enumerate(models)
        },
    }


def _summarize(
    trials: list[dict[str, Any]], grouping: dict[str, Any]
) -> dict[str, Any]:
    row: dict[str, Any] = dict(grouping)
    for metric in ("avg_satisfaction", "avg_cost", "constraint_gap"):
        values = np.asarray([trial[metric] for trial in trials], dtype=float)
        mean = float(np.mean(values))
        margin = (
            1.96 * float(np.std(values, ddof=1)) / math.sqrt(len(values))
            if len(values) > 1
            else 0.0
        )
        row[f"mean_{metric}"] = mean
        row[f"{metric}_ci95_low"] = max(0.0, mean - margin)
        row[f"{metric}_ci95_high"] = min(1.0, mean + margin)
    row["constraint_probability"] = float(
        np.mean([trial["constraint_satisfied"] for trial in trials])
    )
    for key in trials[0]:
        if key.startswith("usage_"):
            row[key] = float(np.mean([trial[key] for trial in trials]))
    row["n_trials"] = len(trials)
    return row


def _run_study(
    contexts: np.ndarray,
    outcomes: np.ndarray,
    models: list[str],
    router: Any,
    trials: int,
    seed: int,
    context_source: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    comparison_trials: list[dict[str, Any]] = []
    comparison_summary: list[dict[str, Any]] = []
    ablation_trials: list[dict[str, Any]] = []
    ablation_summary: list[dict[str, Any]] = []
    methods = tuple(METHOD_LABELS)
    progress_interval = max(1, trials // 20)
    comparison_started = time.monotonic()
    total_comparison_trials = len(EPSILON_VALUES) * trials

    for epsilon in EPSILON_VALUES:
        print(
            f"[{context_source}] Algorithm comparison: epsilon={epsilon:.2f} "
            f"({len(methods)} policies, {trials} replays)",
            flush=True,
        )
        method_results: dict[str, list[dict[str, Any]]] = {
            method: [] for method in methods
        }
        for trial_index in range(trials):
            query_order = rng.permutation(len(outcomes))
            for method in methods:
                result = _study_trial(
                    contexts,
                    outcomes,
                    query_order,
                    models,
                    epsilon,
                    router,
                    method,
                )
                row = {
                    "context_source": context_source,
                    "epsilon": epsilon,
                    "method": method,
                    "method_label": METHOD_LABELS[method],
                    "trial": trial_index,
                    **result,
                }
                comparison_trials.append(row)
                method_results[method].append(result)
            completed_trials = len(method_results[methods[0]])
            if (
                completed_trials % progress_interval == 0
                or completed_trials == trials
            ):
                completed_comparison_trials = (
                    EPSILON_VALUES.index(epsilon) * trials + completed_trials
                )
                elapsed = time.monotonic() - comparison_started
                estimated_total = (
                    elapsed
                    * total_comparison_trials
                    / completed_comparison_trials
                )
                remaining = max(0.0, estimated_total - elapsed)
                print(
                    f"[{context_source}] Algorithm comparison progress: "
                    f"{completed_comparison_trials}/{total_comparison_trials} "
                    f"replay batches "
                    f"({100 * completed_comparison_trials / total_comparison_trials:.1f}%), "
                    f"elapsed {_format_duration(elapsed)}, "
                    f"ETA {_format_duration(remaining)}",
                    flush=True,
                )
        for method in methods:
            comparison_summary.append(
                _summarize(
                    method_results[method],
                    {
                        "context_source": context_source,
                        "epsilon": epsilon,
                        "method": method,
                        "method_label": METHOD_LABELS[method],
                    },
                )
            )

    ablation_results: dict[str, list[dict[str, Any]]] = {
        name: [] for name in ABLATION_CONFIGS
    }
    ablation_started = time.monotonic()
    print(
        f"[{context_source}] Ablations: epsilon={ABLATION_EPSILON:.2f} "
        f"({len(ABLATION_CONFIGS)} variants, {trials} replays)",
        flush=True,
    )
    for trial_index in range(trials):
        query_order = rng.permutation(len(outcomes))
        for name, config in ABLATION_CONFIGS.items():
            result = _study_trial(
                contexts,
                outcomes,
                query_order,
                models,
                ABLATION_EPSILON,
                router,
                "ours",
                ablation=config,
            )
            row = {
                "context_source": context_source,
                "epsilon": ABLATION_EPSILON,
                "method": name,
                "trial": trial_index,
                **result,
            }
            ablation_trials.append(row)
            ablation_results[name].append(result)
        completed_trials = trial_index + 1
        if completed_trials % progress_interval == 0 or completed_trials == trials:
            elapsed = time.monotonic() - ablation_started
            estimated_total = elapsed * trials / completed_trials
            remaining = max(0.0, estimated_total - elapsed)
            print(
                f"[{context_source}] Ablation progress: "
                f"{completed_trials}/{trials} replay batches "
                f"({100 * completed_trials / trials:.1f}%), "
                f"elapsed {_format_duration(elapsed)}, "
                f"ETA {_format_duration(remaining)}",
                flush=True,
            )
    for name in ABLATION_CONFIGS:
        ablation_summary.append(
            _summarize(
                ablation_results[name],
                {
                    "context_source": context_source,
                    "epsilon": ABLATION_EPSILON,
                    "method": name,
                },
            )
        )
    return comparison_trials, comparison_summary, ablation_trials, ablation_summary


def _format_duration(seconds: float) -> str:
    total_seconds = max(0, int(seconds))
    minutes, seconds = divmod(total_seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:d}h {minutes:02d}m"
    if minutes:
        return f"{minutes:d}m {seconds:02d}s"
    return f"{seconds:d}s"


def _plot_summaries(
    rows: list[dict[str, Any]], output_dir: Path, context_source: str
) -> None:
    selected = [row for row in rows if row["context_source"] == context_source]
    for metric, ylabel, filename in (
        ("mean_avg_satisfaction", "Mean satisfaction", "satisfaction"),
        ("mean_avg_cost", "Mean normalized cost", "cost"),
        ("constraint_probability", "Chance-constraint success rate", "constraint"),
    ):
        fig, ax = plt.subplots(figsize=(8, 5))
        for method in METHOD_LABELS:
            group = sorted(
                (row for row in selected if row["method"] == method),
                key=lambda row: row["epsilon"],
            )
            ax.plot(
                [row["epsilon"] for row in group],
                [row[metric] for row in group],
                marker="o",
                label=METHOD_LABELS[method],
            )
        if metric == "mean_avg_satisfaction":
            epsilon_values = sorted({row["epsilon"] for row in selected})
            ax.plot(
                epsilon_values,
                [1.0 - epsilon for epsilon in epsilon_values],
                linestyle=":",
                color="black",
                label="Required satisfaction (1 - epsilon)",
            )
        ax.set_xlabel("Epsilon")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
        ax.legend(fontsize="small")
        fig.tight_layout()
        fig.savefig(output_dir / f"{context_source}_{filename}_by_epsilon.png", dpi=160)
        plt.close(fig)


def _plot_model_selection_by_epsilon(
    rows: list[dict[str, Any]],
    models: list[str],
    output_dir: Path,
    context_source: str,
) -> None:
    selected = [
        row
        for row in rows
        if row["context_source"] == context_source and row["method"] == "ours"
    ]
    if not selected:
        raise ValueError(f"No Ours summary rows for context source {context_source}.")
    selected.sort(key=lambda row: row["epsilon"])
    epsilons = [float(row["epsilon"]) for row in selected]
    bar_width = (
        0.75 * min(np.diff(epsilons))
        if len(epsilons) > 1
        else 0.035
    )
    fig, (ax, table_ax) = plt.subplots(
        2,
        1,
        figsize=(11, 7),
        gridspec_kw={"height_ratios": [3, 1.5]},
    )
    colors = list(MODEL_SELECTION_PALETTE)
    if len(models) > len(colors):
        colors.extend(
            plt.get_cmap("tab20")(
                np.linspace(0.0, 1.0, len(models) - len(colors))
            )
        )
    colors = colors[: len(models)]
    bottoms = np.zeros(len(selected), dtype=float)
    for model, color in zip(models, colors, strict=True):
        proportions = np.asarray(
            [float(row[f"usage_{model}"]) for row in selected],
            dtype=float,
        )
        ax.bar(
            epsilons,
            proportions,
            bottom=bottoms,
            width=bar_width,
            color=color,
            label=model,
        )
        bottoms += proportions
    for left, right in zip(epsilons, epsilons[1:], strict=False):
        ax.axvline(
            (left + right) / 2.0,
            color="black",
            linewidth=1.0,
            zorder=4,
        )
    ax.set_ylabel("Action share")
    ax.set_title("Ours: model selection proportions by epsilon")
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks(epsilons)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        fontsize="small",
    )
    table_ax.axis("off")
    table_values = [
        [f"{100.0 * float(row[f'usage_{model}']):.1f}%" for row in selected]
        for model in models
    ]
    table = table_ax.table(
        cellText=table_values,
        rowLabels=models,
        colLabels=[f"ε={epsilon:.2f}" for epsilon in epsilons],
        cellLoc="center",
        rowLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.35)
    fig.tight_layout()
    fig.savefig(
        output_dir / f"{context_source}_model_selection_by_epsilon.png",
        dpi=160,
    )
    plt.close(fig)


def _plot_ablation_summaries(
    rows: list[dict[str, Any]], output_dir: Path, context_source: str
) -> None:
    selected = [row for row in rows if row["context_source"] == context_source]
    if not selected:
        raise ValueError(f"No ablation summary rows for context source {context_source}.")
    selected.sort(key=lambda row: tuple(ABLATION_CONFIGS).index(row["method"]))
    methods = [row["method"] for row in selected]
    positions = np.arange(len(methods))
    for metric, ylabel, filename in (
        ("mean_avg_satisfaction", "Mean satisfaction", "satisfaction"),
        ("mean_avg_cost", "Mean normalized cost", "cost"),
        ("constraint_probability", "Chance-constraint success rate", "constraint"),
    ):
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar(
            positions,
            [row[metric] for row in selected],
            color="steelblue",
            alpha=0.85,
        )
        if metric == "mean_avg_satisfaction":
            epsilon = float(selected[0]["epsilon"])
            ax.axhline(
                1.0 - epsilon,
                linestyle=":",
                color="black",
                label="Required satisfaction (1 - epsilon)",
            )
            ax.legend(fontsize="small")
        ax.set_xticks(positions, methods)
        ax.set_xlabel("Ablation")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(
            output_dir / f"{context_source}_ablation_{filename}.png",
            dpi=160,
        )
        plt.close(fig)


def _stationary_oracle_cost(
    outcome_probabilities: np.ndarray,
    costs: np.ndarray,
    epsilon: float,
) -> tuple[float, float]:
    mean_success = np.mean(outcome_probabilities, axis=0)
    target = 1.0 - epsilon
    feasible_costs: list[tuple[float, float]] = [
        (float(costs[index]), float(mean_success[index]))
        for index in range(len(costs))
        if mean_success[index] >= target
    ]

    for left in range(len(costs)):
        for right in range(left + 1, len(costs)):
            left_success = float(mean_success[left])
            right_success = float(mean_success[right])
            if (left_success - target) * (right_success - target) >= 0:
                continue
            left_weight = (target - right_success) / (
                left_success - right_success
            )
            expected_cost = (
                left_weight * costs[left] + (1.0 - left_weight) * costs[right]
            )
            feasible_costs.append((float(expected_cost), target))

    if not feasible_costs:
        raise ValueError(
            "No stationary model-only policy meets the expected-satisfaction "
            f"target {target:.3f} for this horizon subset; best available "
            f"mean satisfaction is {float(np.max(mean_success)):.3f}."
        )
    return min(feasible_costs, key=lambda item: item[0])


def _mean_ci95(values: list[float]) -> tuple[float, float, float]:
    array = np.asarray(values, dtype=float)
    mean = float(np.mean(array))
    margin = (
        1.96 * float(np.std(array, ddof=1)) / math.sqrt(len(array))
        if len(array) > 1
        else 0.0
    )
    return mean, mean - margin, mean + margin


def _run_horizon_studies(
    *,
    study_contexts: tuple[tuple[str, np.ndarray], ...],
    outcomes: np.ndarray,
    outcome_probabilities: np.ndarray,
    models: list[str],
    router: Any,
    trials: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if any(horizon > len(outcomes) for horizon in HORIZON_VALUES):
        raise ValueError(
            f"Horizon values {HORIZON_VALUES} exceed the available "
            f"{len(outcomes)} routing examples."
        )
    rng = np.random.default_rng(seed)
    sample_orders = [rng.permutation(len(outcomes)) for _ in range(trials)]
    trial_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    oracle_cost, oracle_satisfaction = _stationary_oracle_cost(
        outcome_probabilities,
        router.COSTS,
        HORIZON_EPSILON,
    )
    progress_interval = max(1, trials // 20)
    total_replay_batches = len(study_contexts) * len(HORIZON_VALUES) * trials
    completed_replay_batches = 0
    started = time.monotonic()

    for context_source, contexts in study_contexts:
        for horizon in HORIZON_VALUES:
            print(
                f"[{context_source}] Horizon comparison: T={horizon}, "
                f"epsilon={HORIZON_EPSILON:.2f} ({trials} replays)",
                flush=True,
            )
            grouped_results: dict[str, list[dict[str, Any]]] = {
                method: [] for method in METHOD_LABELS
            }
            for trial_index, sample_order in enumerate(sample_orders):
                query_order = sample_order[:horizon]
                for method in METHOD_LABELS:
                    result = _study_trial(
                        contexts,
                        outcomes,
                        query_order,
                        models,
                        HORIZON_EPSILON,
                        router,
                        method,
                    )
                    row = {
                        "context_source": context_source,
                        "horizon": horizon,
                        "epsilon": HORIZON_EPSILON,
                        "method": method,
                        "method_label": METHOD_LABELS[method],
                        "trial": trial_index,
                        "algorithm_cost": result["avg_cost"],
                        "oracle_cost": oracle_cost,
                        "cost_regret_per_round": result["avg_cost"] - oracle_cost,
                        "cumulative_cost_regret": horizon
                        * (result["avg_cost"] - oracle_cost),
                        "algorithm_satisfaction": result["avg_satisfaction"],
                        "oracle_satisfaction": oracle_satisfaction,
                        "constraint_satisfied": float(
                            result["constraint_satisfied"]
                        ),
                    }
                    trial_rows.append(row)
                    grouped_results[method].append(row)
                completed_replay_batches += 1
                if (
                    trial_index + 1 == trials
                    or (trial_index + 1) % progress_interval == 0
                ):
                    elapsed = time.monotonic() - started
                    estimated_total = (
                        elapsed * total_replay_batches / completed_replay_batches
                    )
                    remaining = max(0.0, estimated_total - elapsed)
                    print(
                        f"[{context_source}] Horizon progress: "
                        f"{completed_replay_batches}/{total_replay_batches} "
                        f"replay batches "
                        f"({100 * completed_replay_batches / total_replay_batches:.1f}%), "
                        f"elapsed {_format_duration(elapsed)}, "
                        f"ETA {_format_duration(remaining)}",
                        flush=True,
                    )

            for method, method_rows in grouped_results.items():
                summary: dict[str, Any] = {
                    "context_source": context_source,
                    "horizon": horizon,
                    "epsilon": HORIZON_EPSILON,
                    "method": method,
                    "method_label": METHOD_LABELS[method],
                    "n_trials": len(method_rows),
                    "constraint_probability": float(
                        np.mean(
                            [row["constraint_satisfied"] for row in method_rows]
                        )
                    ),
                }
                for metric in (
                    "algorithm_cost",
                    "oracle_cost",
                    "cost_regret_per_round",
                    "cumulative_cost_regret",
                    "algorithm_satisfaction",
                    "oracle_satisfaction",
                ):
                    mean, low, high = _mean_ci95(
                        [row[metric] for row in method_rows]
                    )
                    summary[f"mean_{metric}"] = mean
                    summary[f"{metric}_ci95_low"] = low
                    summary[f"{metric}_ci95_high"] = high
                summary_rows.append(summary)
    return trial_rows, summary_rows


def _plot_horizon_summaries(
    rows: list[dict[str, Any]], output_dir: Path, context_source: str
) -> None:
    selected = [
        row
        for row in rows
        if row["context_source"] == context_source and "trial" not in row
    ]
    if not selected:
        raise ValueError(f"No horizon summaries for context source {context_source}.")
    selected.sort(key=lambda row: (row["method"], row["horizon"]))

    fig, ax = plt.subplots(figsize=(8, 5))
    for method in METHOD_LABELS:
        group = [row for row in selected if row["method"] == method]
        horizons = [int(row["horizon"]) for row in group]
        mean = np.asarray([row["mean_algorithm_cost"] for row in group])
        low = np.asarray([row["algorithm_cost_ci95_low"] for row in group])
        high = np.asarray([row["algorithm_cost_ci95_high"] for row in group])
        ax.errorbar(
            horizons,
            mean,
            yerr=np.vstack((mean - low, high - mean)),
            marker="o",
            capsize=3,
            label=METHOD_LABELS[method],
        )
    oracle_rows = [
        min(
            (row for row in selected if row["horizon"] == horizon),
            key=lambda row: list(METHOD_LABELS).index(row["method"]),
        )
        for horizon in HORIZON_VALUES
    ]
    oracle_mean = np.asarray([row["mean_oracle_cost"] for row in oracle_rows])
    oracle_low = np.asarray([row["oracle_cost_ci95_low"] for row in oracle_rows])
    oracle_high = np.asarray([row["oracle_cost_ci95_high"] for row in oracle_rows])
    ax.errorbar(
        HORIZON_VALUES,
        oracle_mean,
        yerr=np.vstack((oracle_mean - oracle_low, oracle_high - oracle_mean)),
        marker="s",
        linestyle="--",
        color="black",
        capsize=3,
        label="Stationary constrained oracle",
    )
    ax.set_xlabel("Horizon T (examples sampled from the 1,000 held-out prompts)")
    ax.set_ylabel("Average normalized cost")
    ax.set_title(
        f"Algorithm vs stationary oracle by horizon "
        f"({context_source}, ε={HORIZON_EPSILON:.2f})"
    )
    ax.set_xticks(HORIZON_VALUES)
    ax.grid(alpha=0.25)
    ax.legend(fontsize="small")
    fig.tight_layout()
    fig.savefig(
        output_dir / f"{context_source}_horizon_cost_vs_oracle.png",
        dpi=160,
    )
    plt.close(fig)

    _plot_horizon_cost_regret_per_round(selected, output_dir, context_source)

    for metric, ylabel, filename in (
        (
            "cumulative_cost_regret",
            "Cumulative cost regret",
            "horizon_cumulative_cost_regret",
        ),
    ):
        fig, ax = plt.subplots(figsize=(8, 5))
        for method in METHOD_LABELS:
            group = [row for row in selected if row["method"] == method]
            horizons = [int(row["horizon"]) for row in group]
            mean = np.asarray([row[f"mean_{metric}"] for row in group])
            low = np.asarray([row[f"{metric}_ci95_low"] for row in group])
            high = np.asarray([row[f"{metric}_ci95_high"] for row in group])
            ax.errorbar(
                horizons,
                mean,
                yerr=np.vstack((mean - low, high - mean)),
                marker="o",
                capsize=3,
                label=METHOD_LABELS[method],
            )
        ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.7)
        ax.set_xlabel("Horizon T")
        ax.set_ylabel(ylabel)
        ax.set_title(
            f"{ylabel} vs horizon ({context_source}, "
            f"ε={HORIZON_EPSILON:.2f})"
        )
        ax.set_xticks(HORIZON_VALUES)
        ax.grid(alpha=0.25)
        ax.legend(fontsize="small")
        fig.tight_layout()
        fig.savefig(output_dir / f"{context_source}_{filename}.png", dpi=160)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for method in METHOD_LABELS:
        group = [row for row in selected if row["method"] == method]
        horizons = [int(row["horizon"]) for row in group]
        mean = np.asarray([row["mean_algorithm_satisfaction"] for row in group])
        low = np.asarray([row["algorithm_satisfaction_ci95_low"] for row in group])
        high = np.asarray([row["algorithm_satisfaction_ci95_high"] for row in group])
        ax.errorbar(
            horizons,
            mean,
            yerr=np.vstack((mean - low, high - mean)),
            marker="o",
            capsize=3,
            label=METHOD_LABELS[method],
        )
    ax.axhline(
        1.0 - HORIZON_EPSILON,
        linestyle=":",
        color="black",
        label="Required satisfaction (1 - epsilon)",
    )
    ax.set_xlabel("Horizon T")
    ax.set_ylabel("Mean satisfaction")
    ax.set_title(
        f"Satisfaction vs horizon ({context_source}, ε={HORIZON_EPSILON:.2f})"
    )
    ax.set_xticks(HORIZON_VALUES)
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.25)
    ax.legend(fontsize="small")
    fig.tight_layout()
    fig.savefig(
        output_dir / f"{context_source}_horizon_satisfaction.png",
        dpi=160,
    )
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    plotted_any = False
    for method in METHOD_LABELS:
        group = [
            row
            for row in selected
            if row["method"] == method
            and row["mean_cumulative_cost_regret"] > 0.0
            and row["cumulative_cost_regret_ci95_low"] > 0.0
        ]
        if len(group) < 2:
            continue
        horizons = np.asarray([int(row["horizon"]) for row in group])
        mean = np.asarray([row["mean_cumulative_cost_regret"] for row in group])
        low = np.asarray(
            [row["cumulative_cost_regret_ci95_low"] for row in group]
        )
        high = np.asarray(
            [row["cumulative_cost_regret_ci95_high"] for row in group]
        )
        ax.errorbar(
            horizons,
            mean,
            yerr=np.vstack((mean - low, high - mean)),
            marker="o",
            capsize=3,
            label=METHOD_LABELS[method],
        )
        plotted_any = True
    if plotted_any:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.legend(fontsize="small")
    else:
        ax.text(
            0.5,
            0.5,
            "No methods have two positive regret estimates\nwith positive 95% CI lower bounds.",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
    ax.set_xlabel("Horizon T (log scale)")
    ax.set_ylabel("Cumulative cost regret (log scale)")
    ax.set_title(f"Cumulative regret scaling ({context_source})")
    ax.grid(alpha=0.25, which="both")
    fig.tight_layout()
    fig.savefig(
        output_dir / f"{context_source}_horizon_cumulative_cost_regret_loglog.png",
        dpi=160,
    )
    plt.close(fig)


def _plot_horizon_cost_regret_per_round(
    rows: list[dict[str, Any]], output_dir: Path, context_source: str
) -> None:
    selected = sorted(
        (row for row in rows if row["method"] == "ours"),
        key=lambda row: row["horizon"],
    )
    if not selected:
        raise ValueError(f"No Ours horizon rows for context source {context_source}.")
    horizons = np.asarray([int(row["horizon"]) for row in selected])
    mean = np.asarray([row["mean_cost_regret_per_round"] for row in selected])
    low = np.asarray([row["cost_regret_per_round_ci95_low"] for row in selected])
    high = np.asarray([row["cost_regret_per_round_ci95_high"] for row in selected])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(
        horizons,
        mean,
        yerr=np.vstack((mean - low, high - mean)),
        color="blue",
        marker="o",
        capsize=3,
        label="Ours: online − stationary oracle",
    )
    ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.7)
    ax.set_xlabel("Horizon T")
    ax.set_ylabel("Average per-round cost (online − stationary oracle)")
    ax.set_title(
        f"Ours: average per-round cost difference by horizon ({context_source})"
    )
    ax.set_xticks(sorted({int(row["horizon"]) for row in selected}))
    ax.grid(alpha=0.25)
    ax.legend(fontsize="small")
    fig.tight_layout()
    fig.savefig(
        output_dir / f"{context_source}_horizon_cost_regret_per_round.png",
        dpi=160,
    )
    plt.close(fig)


def _horizon_scaling_exponent(
    rows: list[dict[str, Any]], context_source: str, method: str
) -> float | None:
    selected = [
        row
        for row in rows
        if row["context_source"] == context_source
        and row["method"] == method
        and row["mean_cumulative_cost_regret"] > 0.0
        and row["cumulative_cost_regret_ci95_low"] > 0.0
    ]
    if len(selected) < 2:
        return None
    return float(
        np.polyfit(
            np.log([row["horizon"] for row in selected]),
            np.log([row["mean_cumulative_cost_regret"] for row in selected]),
            1,
        )[0]
    )


def _multi_user_trial(
    contexts: np.ndarray,
    outcomes: np.ndarray,
    sample_order: np.ndarray,
    user_schedule: np.ndarray,
    router: Any,
    personalized: bool,
) -> list[dict[str, Any]]:
    user_count, _, _, dimension = contexts.shape
    horizon = len(sample_order)
    epsilon = MULTI_USER_EPSILON
    eta = router.ETA_MULTIPLIER * router.compute_eta(horizon, epsilon)
    rho = router.RHO_MULTIPLIER * router.compute_rho(horizon)
    beta = router.BETA
    matrices = [
        beta * np.eye(dimension)
        for _ in range(user_count if personalized else 1)
    ]
    feature_histories: list[list[np.ndarray]] = [
        [] for _ in range(user_count if personalized else 1)
    ]
    label_histories: list[list[float]] = [
        [] for _ in range(user_count if personalized else 1)
    ]
    theta_hats = [
        np.zeros(dimension, dtype=float)
        for _ in range(user_count if personalized else 1)
    ]
    queues = np.zeros(user_count, dtype=float)
    selected_outcomes: list[list[int]] = [[] for _ in range(user_count)]
    selected_costs: list[list[float]] = [[] for _ in range(user_count)]

    for step, prompt_index in enumerate(sample_order, start=1):
        for user in user_schedule[step - 1]:
            user_index = int(user)
            estimator_index = user_index if personalized else 0
            x_t = contexts[user_index, prompt_index]
            matrix_inv = np.linalg.inv(matrices[estimator_index])
            logits = x_t @ theta_hats[estimator_index]
            means = np.exp(-np.logaddexp(0.0, -logits))
            alpha_t = router.compute_alpha_t(step)
            uncertainty = np.sqrt(
                np.maximum(
                    0.0,
                    np.einsum(
                        "ki,ij,kj->k",
                        x_t,
                        matrix_inv,
                        x_t,
                    ),
                )
            )
            ucbs = means + alpha_t * uncertainty
            action = int(np.argmin(router.COSTS - queues[user_index] * ucbs))
            observed_y = int(outcomes[user_index, prompt_index, action])
            selected_outcomes[user_index].append(observed_y)
            selected_costs[user_index].append(float(router.COSTS[action]))

            target = 1.0 - epsilon + rho
            queues[user_index] = max(
                0.0,
                queues[user_index] + eta * (target - observed_y),
            )

            selected_x = x_t[action].copy()
            feature_histories[estimator_index].append(selected_x)
            label_histories[estimator_index].append(float(observed_y))
            matrices[estimator_index] += np.outer(selected_x, selected_x)
            theta_hats[estimator_index] = _fit_logistic_mle(
                np.asarray(feature_histories[estimator_index]),
                np.asarray(label_histories[estimator_index]),
                dimension,
                beta,
                theta_hats[estimator_index],
            )

    rows = []
    for user_index in range(user_count):
        observed = np.asarray(selected_outcomes[user_index], dtype=float)
        costs = np.asarray(selected_costs[user_index], dtype=float)
        rows.append(
            {
                "user": f"user_{user_index + 1}",
                "mean_avg_satisfaction": float(np.mean(observed)),
                "mean_avg_cost": float(np.mean(costs)),
                "constraint_gap": float(
                    max(0.0, 1.0 - epsilon - float(np.mean(observed)))
                ),
                "constraint_satisfied": bool(
                    np.mean(observed) >= 1.0 - epsilon
                ),
            }
        )
    return rows


def _summarize_multi_user_trials(
    trial_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in trial_rows:
        groups.setdefault((row["method"], row["user"]), []).append(row)
    summaries = []
    for (method, user), rows in groups.items():
        summary: dict[str, Any] = {
            "method": method,
            "user": user,
            "epsilon": MULTI_USER_EPSILON,
            "horizon": 1000,
            "n_trials": len(rows),
            "constraint_probability": float(
                np.mean([row["constraint_satisfied"] for row in rows])
            ),
        }
        for metric in ("mean_avg_satisfaction", "mean_avg_cost", "constraint_gap"):
            mean, low, high = _mean_ci95([float(row[metric]) for row in rows])
            summary[metric] = mean
            summary[f"{metric}_ci95_low"] = low
            summary[f"{metric}_ci95_high"] = high
        summaries.append(summary)
    return summaries


def _plot_multi_user_summaries(
    rows: list[dict[str, Any]], output_dir: Path, context_source: str
) -> None:
    users = [f"user_{index + 1}" for index in range(MULTI_USER_COUNT)]
    metric_settings = (
        ("mean_avg_satisfaction", "Mean satisfaction", "satisfaction"),
        ("mean_avg_cost", "Mean normalized cost", "cost"),
        ("constraint_probability", "Chance-constraint success rate", "constraint"),
    )
    methods = (
        ("personalized", "Personalized: separate θ per user", "tab:blue"),
        ("pooled", "Pooled: one shared θ", "tab:orange"),
    )
    x = np.arange(len(users), dtype=float)
    bar_width = 0.36
    for metric, ylabel, suffix in metric_settings:
        fig, ax = plt.subplots(figsize=(8, 5))
        for method_index, (method, label, color) in enumerate(methods):
            selected = {
                row["user"]: row
                for row in rows
                if row["method"] == method
            }
            values = [float(selected[user][metric]) for user in users]
            positions = x + (method_index - 0.5) * bar_width
            ax.bar(
                positions,
                values,
                width=bar_width,
                color=color,
                label=label,
            )
        if metric == "mean_avg_satisfaction":
            ax.axhline(
                1.0 - MULTI_USER_EPSILON,
                linestyle=":",
                color="black",
                label="Required satisfaction (1 - epsilon)",
            )
            ax.set_ylim(0.3, 1.0)
        if metric == "mean_avg_cost":
            ax.set_ylim(0.4, 0.5)
            for method_index, (method, _, color) in enumerate(methods):
                selected = {
                    row["user"]: row
                    for row in rows
                    if row["method"] == method
                }
                positions = x + (method_index - 0.5) * bar_width
                for position, user in zip(positions, users, strict=True):
                    value = float(selected[user][metric])
                    if value < 0.4:
                        ax.annotate(
                            f"{value:.3f}",
                            (position, 0.402),
                            ha="center",
                            va="bottom",
                            rotation=90,
                            fontsize=8,
                            color=color,
                        )
        if metric == "constraint_probability":
            ax.set_ylim(0.0, 1.0)
        ax.set_xticks(x, users)
        ax.set_xlabel("Simulated user")
        ax.set_ylabel(ylabel)
        ax.set_title(
            f"Personalized vs pooled routing ({context_source}, "
            f"ε={MULTI_USER_EPSILON:.2f})"
        )
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize="small")
        fig.tight_layout()
        fig.savefig(
            output_dir / f"{context_source}_multi_user_{suffix}.png",
            dpi=160,
        )
        plt.close(fig)


def _run_multi_user_study(
    *,
    study_contexts: tuple[tuple[str, np.ndarray], ...],
    judged_contexts: np.ndarray,
    models: list[str],
    router: Any,
    theta_scale: float,
    trials: int,
    seed: int,
    outcome_seed: int,
    output_dir: Path,
) -> None:
    if len(judged_contexts) != 1000:
        raise ValueError(
            "The multi-user comparison requires exactly 1,000 held-out prompts; "
            f"received {len(judged_contexts)}."
        )
    if theta_scale <= 0.0:
        raise ValueError(
            "The multi-user study requires a positive theta scale to create "
            "independent user preferences."
        )

    theta_rng = np.random.default_rng(outcome_seed + 1000000)
    theta_vectors = []
    for _ in range(MULTI_USER_COUNT):
        theta = np.abs(theta_rng.normal(size=judged_contexts.shape[-1]))
        while np.any(theta <= 0.0):
            theta = np.abs(theta_rng.normal(size=judged_contexts.shape[-1]))
        norm = float(np.linalg.norm(theta))
        if norm <= 0.0:
            raise RuntimeError("Generated a zero-norm user theta vector.")
        theta_vectors.append(theta * (theta_scale / norm))
    theta_array = np.asarray(theta_vectors, dtype=np.float64)

    logits = np.einsum("tkd,ud->utk", judged_contexts, theta_array)
    probabilities = np.exp(-np.logaddexp(0.0, -logits))
    outcomes = np.empty(probabilities.shape, dtype=np.int64)
    for user_index in range(MULTI_USER_COUNT):
        uniforms = np.random.default_rng(
            outcome_seed + 1000010 + user_index
        ).random(probabilities[user_index].shape)
        outcomes[user_index] = (uniforms < probabilities[user_index]).astype(int)

    rng = np.random.default_rng(seed)
    trial_rows: list[dict[str, Any]] = []
    schedule_rngs = [
        np.random.default_rng(seed + 50000 + trial_index)
        for trial_index in range(trials)
    ]
    total_batches = len(study_contexts) * trials
    completed = 0
    started = time.monotonic()
    for trial_index in range(trials):
        sample_order = rng.permutation(len(judged_contexts))
        user_schedule = np.asarray(
            [schedule_rngs[trial_index].permutation(MULTI_USER_COUNT)
             for _ in range(len(sample_order))]
        )
        for context_source, contexts in study_contexts:
            for method, personalized in (("personalized", True), ("pooled", False)):
                user_results = _multi_user_trial(
                    contexts=contexts,
                    outcomes=outcomes,
                    sample_order=sample_order,
                    user_schedule=user_schedule,
                    router=router,
                    personalized=personalized,
                )
                for row in user_results:
                    trial_rows.append(
                        {
                            "context_source": context_source,
                            "method": method,
                            "trial": trial_index,
                            **row,
                        }
                    )
            completed += 1
            if completed % max(1, trials // 20) == 0 or completed == total_batches:
                elapsed = time.monotonic() - started
                estimated_total = elapsed * total_batches / completed
                print(
                    f"[{context_source}] Multi-user progress: "
                    f"{completed}/{total_batches} replays "
                    f"({100 * completed / total_batches:.1f}%), "
                    f"elapsed {_format_duration(elapsed)}, "
                    f"ETA {_format_duration(max(0.0, estimated_total - elapsed))}",
                    flush=True,
                )

    summaries = []
    for context_source, _ in study_contexts:
        source_rows = [
            row for row in trial_rows if row["context_source"] == context_source
        ]
        source_summaries = _summarize_multi_user_trials(source_rows)
        summaries.extend(
            {"context_source": context_source, **row}
            for row in source_summaries
        )
        _plot_multi_user_summaries(source_summaries, output_dir, context_source)

    _write_rows(output_dir / "multi_user_trials.csv", trial_rows)
    _write_rows(output_dir / "multi_user_summary.csv", summaries)
    config = {
        "experiment": (
            f"{MULTI_USER_COUNT}-user personalized versus pooled theta learning"
        ),
        "users": [f"user_{index + 1}" for index in range(MULTI_USER_COUNT)],
        "user_count": MULTI_USER_COUNT,
        "prompts_per_user": len(judged_contexts),
        "models": models,
        "theta_vectors": theta_array.tolist(),
        "theta_vector_norms": np.linalg.norm(theta_array, axis=1).tolist(),
        "theta_generation": (
            "Independent seeded absolute standard-normal vectors with strictly "
            "positive elements, normalized to theta_scale."
        ),
        "theta_scale": theta_scale,
        "feedback_source": (
            "Per-user Bernoulli outcomes generated once from true judged "
            "contexts with the user's theta; reused across evaluated context "
            "sources."
        ),
        "epsilon": MULTI_USER_EPSILON,
        "trials": trials,
        "sample_policy": (
            "Each user routes all 1,000 held-out prompts. Each replay uses the "
            "same seeded prompt permutation and user schedule for both methods "
            "and both context sources."
        ),
        "methods": {
            "personalized": (
                "Maintain separate regularized logistic-MLE theta, design "
                "matrix, and confidence bonus history for each user."
            ),
            "pooled": (
                "Maintain one regularized logistic-MLE theta and design matrix "
                "updated with selected observations from all users."
            ),
        },
        "plots": [
            f"{source}_multi_user_{suffix}.png"
            for source, _ in study_contexts
            for suffix in ("satisfaction", "cost", "constraint")
        ],
    }
    with (output_dir / "multi_user_config.json").open(
        "w", encoding="utf-8"
    ) as stream:
        json.dump(config, stream, indent=2)


def run_empirical_studies(
    *,
    records: list[dict[str, Any]],
    test_prompt_ids: list[int],
    models: list[str],
    predicted_metrics: dict[tuple[int, str], list[float]],
    estimated_compute: dict[str, float],
    output_dir: Path,
    seed: int,
    outcome_generator: Callable[
        [np.ndarray, np.ndarray, int], tuple[np.ndarray, np.ndarray]
    ],
    theta_star: np.ndarray,
    outcome_seed: int,
    trials: int = 100,
    horizon_only: bool = False,
    multi_user_only: bool = False,
    neural_predicted_only: bool = False,
) -> None:
    """Compare online policies on judged rewards for the held-out prompt IDs."""
    if trials < 1:
        raise ValueError("trials must be at least one.")
    if horizon_only and multi_user_only:
        raise ValueError(
            "horizon_only and multi_user_only cannot both be enabled."
        )
    if not test_prompt_ids:
        raise ValueError("The held-out routing split is empty.")
    if any(model not in estimated_compute for model in models):
        missing = [model for model in models if model not in estimated_compute]
        raise ValueError(f"Missing estimated compute values for models: {missing}")

    study_started = time.monotonic()
    if multi_user_only:
        study_name = "multi-user personalization comparison"
    elif horizon_only:
        study_name = "finite-horizon comparison"
    else:
        study_name = "judged-data comparisons and ablations"
    print(
        f"Starting {study_name}: {len(test_prompt_ids)} held-out prompts, "
        f"{len(models)} models, {trials} replays per setting.",
        flush=True,
    )
    test_ids = set(test_prompt_ids)
    by_pair: dict[tuple[int, str], dict[str, Any]] = {}
    for record in records:
        query_id = int(record["query_id"])
        model = record["model"]
        if query_id in test_ids and model in models:
            by_pair[(query_id, model)] = record

    model_index = {model: index for index, model in enumerate(models)}
    judged_contexts = np.zeros((len(test_prompt_ids), len(models), 6), dtype=np.float32)
    predicted_contexts = np.zeros_like(judged_contexts)
    outcomes = np.zeros((len(test_prompt_ids), len(models)), dtype=np.int64)
    invalid_pairs = 0

    for prompt_index, query_id in enumerate(test_prompt_ids):
        for model in models:
            record = by_pair.get((query_id, model))
            if record is None:
                raise ValueError(
                    f"Missing held-out pair query_id={query_id}, model={model}."
                )
            index = model_index[model]
            response = str(record.get("response") or "").strip()
            metrics = record.get("judge_metrics") or {}
            try:
                metric_values = {
                    key: float(metrics[key])
                    for key in (
                    "correctness", "relevance", "completeness", "clarity",
                    "instruction_following", "safety", "satisfaction",
                    )
                }
                all_zero_metrics = all(value == 0.0 for value in metric_values.values())
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"Malformed judged pair query_id={query_id}, model={model}."
                ) from error
            values = np.asarray(
                [
                    metric_values[key]
                    for key in (
                        "correctness",
                        "relevance",
                        "completeness",
                        "clarity",
                        "instruction_following",
                        "safety",
                    )
                ],
                dtype=np.float32,
            )
            failed = not response or all_zero_metrics
            if failed:
                values = np.zeros(6, dtype=np.float32)
                invalid_pairs += 1
            if values.shape != (6,) or not np.all(np.isfinite(values)):
                raise ValueError(
                    f"Invalid quality vector query_id={query_id}, model={model}."
                )
            judge_score = metric_values["satisfaction"]
            if not math.isfinite(judge_score) or not 0.0 <= judge_score <= 1.0:
                raise ValueError(
                    f"Invalid judge satisfaction query_id={query_id}, model={model}."
                )
            judged_contexts[prompt_index, index] = values / math.sqrt(6)
            try:
                prediction = np.asarray(
                    predicted_metrics[(query_id, model)], dtype=np.float32
                )
            except KeyError as error:
                raise ValueError(
                    f"Missing neural prediction query_id={query_id}, model={model}."
                ) from error
            if prediction.shape != (7,) or not np.all(np.isfinite(prediction)):
                raise ValueError(
                    f"Invalid neural prediction query_id={query_id}, model={model}."
                )
            predicted_contexts[prompt_index, index] = prediction[:6] / math.sqrt(6)

    print(
        f"Prepared routing matrix; mapped {invalid_pairs} failed/all-zero "
        "judge pairs to zero context.",
        flush=True,
    )
    compute = np.asarray([estimated_compute[model] for model in models], dtype=float)
    if np.any(~np.isfinite(compute)) or np.any(compute <= 0):
        raise ValueError("Estimated compute values must be finite and positive.")
    repo_root = Path(__file__).resolve().parents[2]
    router = _load_router(repo_root, models, compute)
    if multi_user_only:
        output_dir.mkdir(parents=True, exist_ok=True)
        _run_multi_user_study(
            study_contexts=(
                (
                    "true_judged",
                    np.broadcast_to(
                        judged_contexts,
                        (MULTI_USER_COUNT, *judged_contexts.shape),
                    ).copy(),
                ),
                (
                    "neural_predicted",
                    np.broadcast_to(
                        predicted_contexts,
                        (MULTI_USER_COUNT, *predicted_contexts.shape),
                    ).copy(),
                ),
            ),
            judged_contexts=judged_contexts,
            models=models,
            router=router,
            theta_scale=float(np.linalg.norm(theta_star)),
            trials=trials,
            seed=seed,
            outcome_seed=outcome_seed,
            output_dir=output_dir,
        )
        print(
            f"Saved multi-user results and plots to {output_dir.resolve()}.",
            flush=True,
        )
        return

    outcomes, outcome_probabilities = outcome_generator(
        judged_contexts,
        theta_star,
        outcome_seed,
    )
    if outcomes.shape != (len(test_prompt_ids), len(models)):
        raise ValueError(
            "Generated outcome matrix has shape "
            f"{outcomes.shape}; expected {(len(test_prompt_ids), len(models))}."
        )
    if not np.all(np.isin(outcomes, (0, 1))):
        raise ValueError("Generated outcomes must be binary.")
    if outcome_probabilities.shape != outcomes.shape:
        raise ValueError("Generated outcome probabilities have an invalid shape.")
    if (
        not np.all(np.isfinite(outcome_probabilities))
        or np.any(outcome_probabilities < 0.0)
        or np.any(outcome_probabilities > 1.0)
    ):
        raise ValueError("Generated outcome probabilities must be in [0, 1].")
    print(
        "Generated shared Bernoulli rewards with "
        f"mean probability {float(np.mean(outcome_probabilities)):.4f} "
        f"(seed={outcome_seed}).",
        flush=True,
    )
    all_comparison_trials: list[dict[str, Any]] = []
    all_comparison_summary: list[dict[str, Any]] = []
    all_ablation_trials: list[dict[str, Any]] = []
    all_ablation_summary: list[dict[str, Any]] = []
    study_contexts = (
        (("neural_predicted", predicted_contexts),)
        if neural_predicted_only
        else (
            ("true_judged", judged_contexts),
            ("neural_predicted", predicted_contexts),
        )
    )
    if not horizon_only:
        for index, (source, contexts) in enumerate(study_contexts):
            print(
                f"Starting study context {index + 1}/{len(study_contexts)}: {source}.",
                flush=True,
            )
            comparison, summary, ablation, ablation_summary = _run_study(
                contexts,
                outcomes,
                models,
                router,
                trials,
                seed,
                source,
            )
            all_comparison_trials.extend(comparison)
            all_comparison_summary.extend(summary)
            all_ablation_trials.extend(ablation)
            all_ablation_summary.extend(ablation_summary)
            print(f"Finished study context: {source}.", flush=True)

    horizon_trials, horizon_summary = _run_horizon_studies(
        study_contexts=study_contexts,
        outcomes=outcomes,
        outcome_probabilities=outcome_probabilities,
        models=models,
        router=router,
        trials=trials,
        seed=seed + 80000,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    if not horizon_only:
        _write_rows(output_dir / "algorithm_comparison_trials.csv", all_comparison_trials)
        _write_rows(output_dir / "algorithm_comparison_summary.csv", all_comparison_summary)
        _write_rows(output_dir / "ablation_trials.csv", all_ablation_trials)
        _write_rows(output_dir / "ablation_summary.csv", all_ablation_summary)
    _write_rows(output_dir / "horizon_comparison_trials.csv", horizon_trials)
    _write_rows(output_dir / "horizon_comparison_summary.csv", horizon_summary)
    for source, _ in study_contexts:
        if not horizon_only:
            _plot_summaries(all_comparison_summary, output_dir, source)
            _plot_model_selection_by_epsilon(
                all_comparison_summary,
                models,
                output_dir,
                source,
            )
            _plot_ablation_summaries(all_ablation_summary, output_dir, source)
        _plot_horizon_summaries(horizon_summary, output_dir, source)

    standard_plot_names = (
        "satisfaction_by_epsilon",
        "cost_by_epsilon",
        "constraint_by_epsilon",
        "model_selection_by_epsilon",
        "ablation_satisfaction",
        "ablation_cost",
        "ablation_constraint",
    )
    horizon_plot_names = (
        "horizon_cost_vs_oracle",
        "horizon_cost_regret_per_round",
        "horizon_cumulative_cost_regret",
        "horizon_satisfaction",
        "horizon_cumulative_cost_regret_loglog",
    )
    plot_names = [
        f"{source}_{plot_name}.png"
        for source, _ in study_contexts
        for plot_name in (
            horizon_plot_names
            if horizon_only
            else (*standard_plot_names, *horizon_plot_names)
        )
    ]

    config = {
        "routing_prompts": len(test_prompt_ids),
        "test_prompt_ids": test_prompt_ids,
        "models": models,
        "horizon_only": horizon_only,
        "neural_predicted_only": neural_predicted_only,
        "evaluated_context_sources": [source for source, _ in study_contexts],
        "plots": plot_names,
        "estimated_compute_values": estimated_compute,
        "trials_per_setting": trials,
        "replay_seed": seed,
        "horizon": len(test_prompt_ids),
        "epsilon_values": list(EPSILON_VALUES),
        "ablation_epsilon": ABLATION_EPSILON,
        "horizon_values": list(HORIZON_VALUES),
        "horizon_epsilon": HORIZON_EPSILON,
        "horizon_subset_policy": (
            "Each replay uses a seeded random permutation of the 1,000 held-out "
            "examples; each horizon uses the first T examples from that shared "
            "permutation, so horizon subsets are nested and shared across "
            "context sources and comparison methods."
        ),
        "horizon_oracle_policy": (
            "Use one stationary model-only oracle fitted to expected success "
            "probabilities over the full 1,000-example held-out population, "
            "then compare all sampled horizons against that same feasible "
            "benchmark. Short prefixes may not individually satisfy the "
            "expected-satisfaction target even when the full test population "
            "does."
        ),
        "horizon_reward_policy": (
            "Reuse the shared outcomes and probabilities generated once from "
            "the judged contexts; do not regenerate labels for each horizon."
        ),
        "horizon_regret_definition": (
            "Cumulative cost regret is T times the algorithm's mean realized "
            "normalized cost minus the minimum expected normalized cost of the "
            "fixed stationary randomized model-only policy meeting the "
            "1-epsilon expected satisfaction constraint on the full held-out "
            "population."
        ),
        "horizon_empirical_scaling_exponents": {
            source: {
                method: _horizon_scaling_exponent(
                    horizon_summary, source, method
                )
                for method in METHOD_LABELS
            }
            for source, _ in study_contexts
        },
        "eta_by_epsilon": {
            str(epsilon): float(
                router.ETA_MULTIPLIER
                * router.compute_eta(len(test_prompt_ids), epsilon)
            )
            for epsilon in (*EPSILON_VALUES, ABLATION_EPSILON)
        },
        "beta": float(router.BETA),
        "alpha_scale": float(router.ALPHA_SCALE),
        "alpha_scale_multiplier": float(router.ALPHA_SCALE_MULTIPLIER),
        "alpha_formula": f"{router.ALPHA_SCALE:g} / kappa * (0.5 * sqrt(d*log(1+t*L^2/(d*beta)) + 2*log(2/delta_E)) + sqrt(beta)*S)",
        "alpha_parameters": {
            "d": int(router.D),
            "L": 1.0,
            "kappa": 1.0,
            "S": float(router.S),
            "delta_E": "t ** (-ZETA)",
            "ZETA": float(router.ZETA),
        },
        "rho_formula_value": float(
            router.RHO_MULTIPLIER * router.compute_rho(len(test_prompt_ids))
        ),
        "queue_rho_by_epsilon": {
            str(epsilon): float(
                router.RHO_MULTIPLIER
                * router.compute_rho(len(test_prompt_ids))
            )
            for epsilon in (*EPSILON_VALUES, ABLATION_EPSILON)
        },
        "queue_update": "max(0, lambda + eta * (1 - epsilon + rho - Y))",
        "context_normalization": "quality_vector / sqrt(6)",
        "reward_source": "shared Bernoulli outcomes generated from sigmoid(theta_star.T @ judged_x)",
        "reward_generator_theta_argument": theta_star.tolist(),
        "reward_seed": outcome_seed,
        "mean_reward_probability": float(np.mean(outcome_probabilities)),
        "failure_policy": "empty responses and all-zero judge metrics map to zero context; reward is generated from sigmoid(theta_star.T @ x)",
        "confidence_intervals": "normal-approximation 95% intervals over randomized replay trials",
        "failed_pairs_in_routing_split": invalid_pairs,
        "fallback_action": False,
        "method_estimator": "regularized logistic MLE with GLM-UCB confidence bonus",
        "primal_dual_glm_ucb": {
            "theta_estimator": "regularized logistic MLE",
            "ucb": "sigmoid(x.T @ theta_hat) + alpha_t * sqrt(x.T @ V_inv @ x)",
            "queue_update": "max(0, lambda + eta * (1 - epsilon + rho - Y))",
            "design_matrix_update": "V += x_selected @ x_selected.T after every selected model action",
            "special_action": None,
        },
        "comparison_methods": METHOD_LABELS,
        "ablations": {
            name: {
                "use_ucb": config[0],
                "use_queue": config[1],
                "use_rho": config[2],
            }
            for name, config in ABLATION_CONFIGS.items()
        },
    }
    with (output_dir / "empirical_studies_config.json").open(
        "w", encoding="utf-8"
    ) as stream:
        json.dump(config, stream, indent=2)
    print(
        f"Saved study CSVs, plots, and config to {output_dir.resolve()} "
        f"(total elapsed {_format_duration(time.monotonic() - study_started)}).",
        flush=True,
    )
