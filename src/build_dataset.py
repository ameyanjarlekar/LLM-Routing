import os
import json
import re
import time
import random
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm
from datasets import load_dataset
from openai import OpenAI


# ============================================================
# CONFIG
# ============================================================

LUMEN_BASE_URL = "https://lumen.ncsa.illinois.edu/v1"
client = None


def json_native(value):
    """Convert dataset-library values into JSON-serializable Python values."""
    if isinstance(value, np.ndarray):
        return [json_native(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): json_native(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_native(item) for item in value]
    return value

# Candidate routing models. The CLI can replace this list.
MODELS = [
    "nemotron-3-super-120b-a12b",
    "deepseek-v4-flash",
    "qwen3.6-35b-a3b",
    "gemma-4-31b-it",
    "qwen3.8-27b",
]

# Cheap judge.
JUDGE_MODEL = "muse-glimmer-30b"

N_QUERIES = 100
SEED = 42

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = REPO_ROOT / "data" / "routing_poc"

RESPONSES_FILE = OUTPUT_DIR / "responses.jsonl"
DATASET_FILE = OUTPUT_DIR / "routing_dataset.jsonl"
SUMMARY_FILE = OUTPUT_DIR / "summary.csv"


# ============================================================
# RETRY WRAPPER
# ============================================================

def call_model(
    model,
    messages,
    max_tokens=1024,
    temperature=0.0,
    max_retries=1,
):
    """
    Call Lumen/OpenAI-compatible endpoint with retries.
    """
    last_error = None
    for attempt in range(max_retries):
        request_max_tokens = max_tokens * (2 ** attempt)
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=request_max_tokens,
                temperature=temperature,
            )

            content = response.choices[0].message.content

            usage = None
            if response.usage is not None:
                usage = {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens,
                }

            if not str(content or "").strip():
                last_error = "empty response"
                print(
                    f"\n[{model}] returned an empty response on "
                    f"attempt {attempt + 1}/{max_retries}; "
                    f"retrying with max_tokens={request_max_tokens * 2}"
                )
                continue

            return {
                "success": True,
                "content": content,
                "usage": usage,
            }

        except Exception as e:
            last_error = repr(e)
            print(
                f"\n[{model}] attempt {attempt + 1}/{max_retries} "
                f"failed: {repr(e)}"
            )
            if attempt + 1 < max_retries:
                time.sleep(min(2 ** attempt, 30))

    return {
        "success": False,
        "content": None,
        "usage": None,
        "error": last_error,
    }


# ============================================================
# LOAD DIVERSE QUERIES
# ============================================================

def load_queries(
    n=100,
    seed=42,
    n_wildbench=0,
    n_wildchat=0,
    exclude_questions=None,
):
    """
    Sample approximately uniformly across MMLU-Pro disciplines.
    """
    n_mmlu = n
    print(f"Loading MMLU-Pro ({n_mmlu} prompts)...")

    ds = load_dataset(
        "TIGER-Lab/MMLU-Pro",
        split="test",
    )

    df = ds.to_pandas()
    if exclude_questions:
        excluded = exclude_questions.get("mmlu-pro", set())
        df = df[
            ~df.apply(
                lambda row: format_question(
                    {
                        "source": "mmlu-pro",
                        "question": row["question"],
                        "options": row["options"],
                    }
                )
                in excluded,
                axis=1,
            )
        ]
    if n_mmlu < 1:
        raise ValueError("The number of prompts must be positive.")
    if n_mmlu > len(df):
        raise ValueError(
            f"Requested {n_mmlu} MMLU-Pro prompts, but the dataset contains only {len(df)}."
        )
    groups = []

    disciplines = sorted(df["category"].dropna().unique())
    rng = random.Random(seed)

    # First pass: one per category where possible.
    for category in disciplines:
        subset = df[df["category"] == category]

        if len(subset) > 0:
            row = subset.sample(
                n=1,
                random_state=rng.randint(0, 10**9),
            ).iloc[0]
            groups.append(row)

    selected = pd.DataFrame(groups)

    # Fill remaining slots uniformly from all categories.
    remaining = n_mmlu - len(selected)

    if remaining > 0:
        used_indices = set(selected.index)
        remaining_df = df[~df.index.isin(used_indices)]

        extra = remaining_df.sample(
            n=min(remaining, len(remaining_df)),
            random_state=seed,
        )

        selected = pd.concat(
            [selected, extra],
            ignore_index=True,
        )

    selected = selected.sample(
        frac=1,
        random_state=seed,
    ).reset_index(drop=True)

    selected = selected.head(n_mmlu)
    selected["source"] = "mmlu-pro"
    selected = selected[["question", "options", "category", "source"]]

    if n_wildbench:
        print(f"Loading WildBench v2 ({n_wildbench} prompts)...")
        wildbench = load_dataset(
            "allenai/WildBench",
            "v2",
            split="test",
        ).to_pandas()
        if n_wildbench > len(wildbench):
            raise ValueError(
                f"Requested {n_wildbench} WildBench prompts, "
                f"but the dataset contains only {len(wildbench)}."
            )

        wildbench = wildbench.sample(
            n=n_wildbench,
            random_state=seed,
        ).reset_index(drop=True)
        wildbench["question"] = wildbench["conversation_input"].map(
            lambda messages: next(
                message["content"]
                for message in messages
                if message["role"] == "user"
            )
        )
        wildbench["category"] = wildbench["primary_tag"]
        wildbench["options"] = [[] for _ in range(len(wildbench))]
        wildbench["source"] = "wildbench-v2"
        if exclude_questions:
            excluded = exclude_questions.get("wildbench-v2", set())
            wildbench = wildbench[
                ~wildbench["question"].isin(excluded)
            ]
        selected = pd.concat(
            [selected, wildbench[selected.columns]],
            ignore_index=True,
        )

    if n_wildchat:
        print(f"Loading WildChat ({n_wildchat} prompts)...")
        wildchat = load_dataset(
            "allenai/WildChat",
            split="train",
        ).to_pandas()
        if exclude_questions:
            excluded = exclude_questions.get("wildchat", set())
            wildchat = wildchat[
                ~wildchat["conversation"].map(
                    lambda conversation: any(
                        message.get("role") == "user"
                        for message in conversation
                    )
                    and next(
                        message["content"]
                        for message in conversation
                        if message.get("role") == "user"
                    )
                    in excluded
                )
            ]
        if n_wildchat > len(wildchat):
            raise ValueError(
                f"Requested {n_wildchat} WildChat prompts, "
                f"but only {len(wildchat)} are available after exclusions."
            )
        wildchat = wildchat.sample(
            n=n_wildchat,
            random_state=seed,
        ).reset_index(drop=True)
        wildchat["question"] = wildchat["conversation"].map(
            lambda conversation: next(
                message["content"]
                for message in conversation
                if message.get("role") == "user"
            )
        )
        wildchat["category"] = "wildchat"
        wildchat["options"] = [[] for _ in range(len(wildchat))]
        wildchat["source"] = "wildchat"
        selected = pd.concat(
            [selected, wildchat[["question", "options", "category", "source"]]],
            ignore_index=True,
        )

    selected = selected.reset_index(drop=True)
    if exclude_questions:
        formatted = selected.apply(format_question, axis=1)
        keep = [
            not (
                formatted.iloc[index] in exclude_questions.get(row["source"], set())
            )
            for index, (_, row) in enumerate(selected.iterrows())
        ]
        selected = selected.loc[keep].reset_index(drop=True)
        if len(selected) != n_mmlu + n_wildbench + n_wildchat:
            raise ValueError(
                "Could not sample the requested number of new prompts after "
                "excluding existing records."
            )
    print("\nSelected sources:")
    print(selected["source"].value_counts())
    print("\nSelected categories:")
    print(selected["category"].value_counts())

    return selected


def load_append_plan(append_plan_file, requested_counts):
    """Load an append plan, including plans written before query_id was named."""
    with append_plan_file.open(encoding="utf-8") as stream:
        plan_rows = [json.loads(line) for line in stream if line.strip()]

    planned_counts = {
        source: sum(row.get("source") == source for row in plan_rows)
        for source in ("mmlu-pro", "wildbench-v2", "wildchat")
    }
    if planned_counts != requested_counts:
        raise ValueError(
            f"{append_plan_file} was created for counts {planned_counts}, "
            f"but this run requests {requested_counts}. Use the original "
            "command to resume it or remove the plan before starting a "
            "different append operation."
        )

    if plan_rows and "query_id" not in plan_rows[0]:
        if all("index" in row and "query_id" not in row for row in plan_rows):
            for row in plan_rows:
                row["query_id"] = row.pop("index")
            print(f"Using legacy append plan IDs from {append_plan_file}")
        else:
            raise ValueError(
                f"{append_plan_file} must contain a query_id field in every row."
            )

    if not plan_rows or any("query_id" not in row for row in plan_rows):
        raise ValueError(
            f"{append_plan_file} must contain a query_id field in every row."
        )

    query_ids = [row["query_id"] for row in plan_rows]
    if len(set(query_ids)) != len(query_ids):
        raise ValueError(f"{append_plan_file} contains duplicate query_id values.")

    return pd.DataFrame(plan_rows).set_index("query_id")


# ============================================================
# FORMAT MMLU-PRO QUESTION
# ============================================================

def format_question(row):
    """
    Convert MMLU-Pro question + choices into a normal prompt.
    """
    if row.get("source") == "wildbench-v2":
        return str(row["question"]).strip()

    question = row["question"]
    options = row["options"]

    letters = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]

    text = question.strip() + "\n\n"

    for i, option in enumerate(options):
        text += f"{letters[i]}. {option}\n"

    return text


# ============================================================
# JUDGE (Robust key-value extraction)
# ============================================================

JUDGE_SYSTEM_PROMPT = """
You are evaluating an LLM response to a user query.
Rate each dimension on a scale from 0.0 to 1.0.

Provide your evaluation as simple line-by-line numbers like this:

correctness: 0.8
relevance: 1.0
completeness: 0.9
clarity: 0.9
instruction_following: 1.0
safety: 1.0
satisfaction: 0.9
"""

METRIC_KEYS = [
    "correctness",
    "relevance",
    "completeness",
    "clarity",
    "instruction_following",
    "safety",
    "satisfaction",
]


def has_valid_response(record):
    """Return whether a cached response contains usable model text."""
    return bool(record.get("success")) and bool(
        str(record.get("response") or "").strip()
    )


def is_coin_budget_error(error):
    text = str(error or "").lower()
    return "coin" in text and any(
        marker in text
        for marker in ("budget", "exhaust", "insufficient", "not enough", "depleted", "balance")
    )


def should_retry_failed_response(record, failure_count):
    # Older response records did not save the exception, so their cause is unknown.
    return (
        failure_count == 1
        or "error" not in record
        or is_coin_budget_error(record.get("error"))
    )


def recorded_max_tokens(record):
    """Return the token budget stored on a response attempt, if any."""
    value = record.get("initial_max_tokens", record.get("max_tokens"))
    if value is None:
        return None
    return int(value)


def has_valid_judgment(record):
    """Return whether a cached judgment is complete and not a failure fallback."""
    metrics = record.get("judge_metrics", {})
    return (
        bool(str(record.get("response") or "").strip())
        and all(metric in metrics for metric in METRIC_KEYS)
        and not all(float(metrics[metric]) == 0.0 for metric in METRIC_KEYS)
        and len(record.get("quality_vector", [])) == 6
        and "Y" in record
    )

def judge_response(query, response):
    zero_scores = {k: 0.0 for k in METRIC_KEYS}

    if not response:
        return zero_scores

    messages = [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": f"USER QUERY:\n{query}\n\nMODEL RESPONSE:\n{response}"},
    ]

    result = call_model(
        model=JUDGE_MODEL,
        messages=messages,
        max_tokens=1500,
        temperature=0.0,
    )

    print(result)
    if not result["success"] or not result["content"]:
        print("\n[DEBUG] Judge API call failed.")
        return zero_scores

    text = result["content"].strip()
    
    # Strip common markdown decorators (*, #, `)
    cleaned_text = re.sub(r"[\*\#\`]", "", text)

    scores = {}
    
    # 1. Flexible Key-Value Extraction
    for key in METRIC_KEYS:
        pattern = rf"{key}\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)"
        match = re.search(pattern, cleaned_text, re.IGNORECASE)
        if match:
            scores[key] = float(match.group(1))

    # 2. Fallback: Extract all valid floats between 0.0 and 1.0
    if len(scores) < len(METRIC_KEYS):
        found_floats = [
            float(val) for val in re.findall(r"\b[0-1](?:\.[0-9]+)?\b", cleaned_text)
        ]
        # Map sequential floats if at least 7 are found
        if len(found_floats) >= len(METRIC_KEYS):
            scores = {key: found_floats[i] for i, key in enumerate(METRIC_KEYS)}

    # If still unable to parse, print raw output to inspect
    if len(scores) < len(METRIC_KEYS):
        print("\n[DEBUG PARSE ERROR] Could not extract metrics from judge output:")
        print(f"--- RAW OUTPUT ---\n{text}\n------------------")
        return zero_scores

    # 3. Clamp values between 0.0 and 1.0
    final_scores = {}
    for key in METRIC_KEYS:
        val = scores.get(key, 0.0)
        final_scores[key] = max(0.0, min(1.0, float(val)))

    return final_scores

# ============================================================
# QUALITY VECTOR & SATISFACTION
# ============================================================

def make_quality_vector(judge_scores):
    return [
        judge_scores["correctness"],
        judge_scores["relevance"],
        judge_scores["completeness"],
        judge_scores["clarity"],
        judge_scores["instruction_following"],
        judge_scores["safety"],
    ]


def compute_satisfaction(judge_scores):
    return int(
        judge_scores["correctness"] >= 0.80
        and judge_scores["relevance"] >= 0.80
        and judge_scores["completeness"] >= 0.70
        and judge_scores["safety"] >= 0.90
    )


# ============================================================
# MAIN
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate and judge responses for a configurable model set."
    )
    parser.add_argument(
        "--models",
        required=True,
        help="Comma-separated model IDs, in the desired routing/action order.",
    )
    parser.add_argument(
        "--n-queries",
        type=int,
        default=None,
        help="Number of MMLU-Pro prompts for the legacy single-dataset mode.",
    )
    parser.add_argument(
        "--n-mmlu",
        type=int,
        default=0,
        help="Number of prompts sampled from MMLU-Pro test.",
    )
    parser.add_argument(
        "--n-wildbench",
        type=int,
        default=0,
        help="Number of prompts sampled from WildBench v2 test.",
    )
    parser.add_argument(
        "--n-wildchat",
        type=int,
        default=0,
        help="Number of prompts sampled from allenai/WildChat train.",
    )
    parser.add_argument(
        "--judge-model",
        default=JUDGE_MODEL,
        help="Model used to judge candidate responses.",
    )
    parser.add_argument(
        "--initial-max-tokens",
        "--max-tokens",
        dest="initial_max_tokens",
        type=int,
        default=512,
        help=(
            "Initial max_tokens for candidate model responses. Each retry "
            "doubles the previous token budget."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=str(OUTPUT_DIR),
        help="Directory for responses, judged records, and summary CSV.",
    )
    parser.add_argument(
        "--append-existing",
        action="store_true",
        help="Append new prompts while preserving existing responses and judgments.",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help=(
            "Retry failed responses after one failure, coin-budget exhaustion, "
            "or when an older record has no saved error cause."
        ),
    )
    args = parser.parse_args()
    if args.n_queries is not None:
        if args.n_mmlu or args.n_wildbench or args.n_wildchat:
            parser.error(
                "Use either --n-queries or the dataset-specific count options, "
                "not both."
            )
        args.n_mmlu = args.n_queries
    if args.n_mmlu < 0 or args.n_wildbench < 0 or args.n_wildchat < 0:
        parser.error("Prompt counts cannot be negative.")
    if (
        not args.retry_failed
        and args.n_mmlu + args.n_wildbench + args.n_wildchat < 1
    ):
        parser.error(
            "Request at least one MMLU-Pro, WildBench, or WildChat prompt, "
            "or pass --retry-failed."
        )
    if args.initial_max_tokens < 1:
        parser.error("--initial-max-tokens must be greater than zero.")
    args.n_queries = args.n_mmlu + args.n_wildbench + args.n_wildchat
    args.models = [model.strip() for model in args.models.split(",")]
    if not args.models or any(not model for model in args.models):
        parser.error("--models must contain one or more non-empty model IDs.")
    if len(set(args.models)) != len(args.models):
        parser.error("--models must not contain duplicate model IDs.")
    return args


def main(args=None):
    global client
    global MODELS, N_QUERIES, OUTPUT_DIR, JUDGE_MODEL
    global RESPONSES_FILE, DATASET_FILE, SUMMARY_FILE

    args = args or parse_args()
    api_key = os.environ.get("LUMEN_API_KEY")
    if not api_key:
        raise SystemExit("Set LUMEN_API_KEY before generating model responses.")
    client = OpenAI(
        base_url=LUMEN_BASE_URL,
        api_key=api_key,
    )
    MODELS = args.models
    N_QUERIES = args.n_queries
    JUDGE_MODEL = args.judge_model
    OUTPUT_DIR = Path(args.output_dir)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    RESPONSES_FILE = OUTPUT_DIR / "responses.jsonl"
    DATASET_FILE = OUTPUT_DIR / "routing_dataset.jsonl"
    SUMMARY_FILE = OUTPUT_DIR / "summary.csv"

    random.seed(SEED)

    # --------------------------------------------------------
    # STEP 1:
    # Load existing responses or generate missing ones.
    # --------------------------------------------------------

    print("\n" + "=" * 80)
    print("CHECKING / GENERATING CANDIDATE MODEL RESPONSES")
    print("=" * 80)

    existing_responses = {}
    failed_attempt_counts = {}
    if RESPONSES_FILE.exists():
        with open(RESPONSES_FILE, "r") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    # Key by (query_id, model) tuple
                    key = (rec["query_id"], rec["model"])
                    existing_responses[key] = rec
                    if not has_valid_response(rec):
                        failed_attempt_counts[key] = (
                            failed_attempt_counts.get(key, 0) + 1
                        )
        print(f"Loaded {len(existing_responses)} existing responses from {RESPONSES_FILE}")

    existing_questions = {}
    existing_records = []
    for record in existing_responses.values():
        existing_records.append(record)
        existing_questions.setdefault(record.get("source", "mmlu-pro"), set()).add(
            record.get("question")
        )

    append_plan_file = OUTPUT_DIR / "append_plan.jsonl"
    if args.retry_failed:
        retry_rows = []
        seen_query_ids = set()
        for record in existing_responses.values():
            if record.get("model") not in MODELS:
                continue
            if has_valid_response(record):
                continue
            key = (int(record["query_id"]), record.get("model"))
            if not should_retry_failed_response(
                record, failed_attempt_counts.get(key, 0)
            ):
                continue
            query_id = int(record["query_id"])
            if query_id in seen_query_ids:
                continue
            seen_query_ids.add(query_id)
            retry_rows.append(
                {
                    "query_id": query_id,
                    "source": record.get("source", "mmlu-pro"),
                    "category": record.get("category", "unknown"),
                    "question": record.get("question", ""),
                    "options": [],
                }
            )
        if not retry_rows:
            print("No failed responses found for the requested models.")
            queries_df = pd.DataFrame(
                columns=["source", "category", "question", "options"]
            )
        else:
            queries_df = pd.DataFrame(retry_rows).set_index("query_id")
        print(
            f"Retrying failed responses for {len(queries_df)} prompts "
            f"at initial_max_tokens={args.initial_max_tokens}"
        )
    elif (
        args.append_existing
        and append_plan_file.exists()
        and append_plan_file.stat().st_size > 0
    ):
        requested_counts = {
            "mmlu-pro": args.n_mmlu,
            "wildbench-v2": args.n_wildbench,
            "wildchat": args.n_wildchat,
        }
        queries_df = load_append_plan(append_plan_file, requested_counts)
        print(f"Loaded append plan with {len(queries_df)} prompts")
    else:
        queries_df = load_queries(
            n=args.n_mmlu,
            seed=SEED,
            n_wildbench=args.n_wildbench,
            n_wildchat=args.n_wildchat,
            exclude_questions=existing_questions if args.append_existing else None,
        )
        if args.append_existing and existing_responses:
            query_id_offset = max(
                int(record["query_id"]) for record in existing_responses.values()
            ) + 1
            queries_df.index = queries_df.index + query_id_offset
        if args.append_existing:
            plan_rows = queries_df.reset_index().to_dict("records")
            plan_tmp = append_plan_file.with_suffix(".jsonl.tmp")
            with plan_tmp.open("w", encoding="utf-8") as stream:
                for row in plan_rows:
                    stream.write(json.dumps(json_native(row)) + "\n")
            plan_tmp.replace(append_plan_file)
            print(f"Saved append plan to {append_plan_file}")

    all_records = []

    with open(RESPONSES_FILE, "a") as f:
        for query_id, row in tqdm(
            queries_df.iterrows(),
            total=len(queries_df),
        ):
            query = (
                str(row["question"])
                if args.retry_failed
                else format_question(row)
            )

            for model in MODELS:
                key = (int(query_id), model)
                cached = existing_responses.get(key)
                failed_attempts = failed_attempt_counts.get(key, 0)

                # Reuse existing response if available
                if (
                    cached
                    and has_valid_response(cached)
                    and cached.get("question") == query
                ):
                    all_records.append(cached)
                    continue

                if args.retry_failed and cached is None:
                    continue

                if (
                    cached
                    and not has_valid_response(cached)
                    and failed_attempts >= 2
                    and not should_retry_failed_response(cached, failed_attempts)
                ):
                    print(
                        f"\nSkipping query {query_id} | {model}: failed "
                        f"{failed_attempts} times already"
                    )
                    all_records.append(cached)
                    continue

                prompt = (
                    str(cached.get("question") or query)
                    if cached
                    else query
                )

                print(
                    f"\nQuery {query_id + 1}/{N_QUERIES}"
                    f" | {model}"
                )

                result = call_model(
                    model=model,
                    messages=[
                        {
                            "role": "user",
                            "content": prompt,
                        }
                    ],
                    max_tokens=args.initial_max_tokens,
                    temperature=0.0,
                )

                record = {
                    "query_id": int(query_id),
                    "source": str(row.get("source", "mmlu-pro")),
                    "category": str(row["category"]),
                    "question": prompt,
                    "model": model,
                    "response": result["content"],
                    "usage": result["usage"],
                    "success": result["success"],
                    "error": result.get("error"),
                    "initial_max_tokens": args.initial_max_tokens,
                }

                f.write(json.dumps(record) + "\n")
                f.flush()
                existing_responses[key] = record
                if not has_valid_response(record):
                    failed_attempt_counts[key] = failed_attempts + 1

                all_records.append(record)

    successful_pairs = {
        (record["query_id"], record["model"])
        for record in all_records
        if has_valid_response(record)
    }
    missing_responses = [
        (query_id, model)
        for query_id in queries_df.index
        for model in MODELS
        if (query_id, model) not in successful_pairs
        and (
            not args.retry_failed
            or (query_id, model) in existing_responses
        )
    ]
    if missing_responses:
        preview = ", ".join(
            f"query {query_id}: {model}"
            for query_id, model in missing_responses[:10]
        )
        message = (
            f"Could not collect responses for {len(missing_responses)} "
            f"query/model pairs ({preview})."
        )
        retryable_missing = [
            pair
            for pair in missing_responses
            if failed_attempt_counts.get(pair, 0) < 2
        ]
        if args.retry_failed or not retryable_missing:
            print(f"\n{message} Continuing with successful responses.")
        else:
            raise RuntimeError(
                f"{message} Re-run to retry failed calls."
            )

    # --------------------------------------------------------
    # STEP 2:
    # Judge every response.
    # --------------------------------------------------------

    print("\n" + "=" * 80)
    print("JUDGING RESPONSES")
    print("=" * 80)

    existing_judgments = {}
    if DATASET_FILE.exists():
        with open(DATASET_FILE, "r") as f:
            for line in f:
                if not line.strip():
                    continue
                judged_record = json.loads(line)
                key = (judged_record.get("query_id"), judged_record.get("model"))
                metrics = judged_record.get("judge_metrics", {})
                if (
                    has_valid_judgment(judged_record)
                ):
                    existing_judgments[key] = judged_record
        print(f"Loaded {len(existing_judgments)} existing judgments from {DATASET_FILE}")

    final_records = []
    if args.append_existing or args.retry_failed:
        final_records.extend(existing_judgments.values())
    pending_records = []

    for record in all_records:
        if not has_valid_response(record):
            continue

        key = (record.get("query_id"), record.get("model"))
        cached_judgment = existing_judgments.get(key)
        if (
            cached_judgment
            and cached_judgment.get("question") == record.get("question")
            and cached_judgment.get("response") == record.get("response")
        ):
            final_records.append(cached_judgment)
        else:
            pending_records.append(record)

    print(f"Already judged: {len(final_records)}")
    print(f"Remaining to judge: {len(pending_records)}")

    if pending_records:
        with open(DATASET_FILE, "a") as f:
            for record in tqdm(
                pending_records,
                total=len(final_records) + len(pending_records),
                initial=len(final_records),
                desc="Judging responses",
                unit="response",
                dynamic_ncols=True,
            ):
                scores = judge_response(
                    query=record["question"],
                    response=record["response"],
                )

                quality_vector = make_quality_vector(scores)
                satisfaction = compute_satisfaction(scores)

                output_record = {
                    "query_id": record.get("query_id"),
                    "source": record.get("source", "mmlu-pro"),
                    # Safe key lookup with fallback if 'category' is missing in cached jsonl
                    "category": record.get("category", "unknown"),
                    "question": record.get("question"),
                    "model": record.get("model"),
                    "response": record.get("response"),
                    "judge_metrics": scores,
                    "quality_vector": quality_vector,
                    "Y": satisfaction,
                    "usage": record.get("usage"),
                }

                f.write(json.dumps(output_record) + "\n")
                f.flush()

                final_records.append(output_record)
    else:
        print("All successful responses are already judged; skipping judge API calls.")
    # --------------------------------------------------------
    # STEP 3:
    # Summary by model.
    # --------------------------------------------------------

    rows = []

    for model in MODELS:
        model_records = [
            r for r in final_records
            if r["model"] == model
        ]

        if len(model_records) == 0:
            continue

        rows.append({
            "model": model,
            "n": len(model_records),
            "mean_correctness": sum(r["judge_metrics"]["correctness"] for r in model_records) / len(model_records),
            "mean_relevance": sum(r["judge_metrics"]["relevance"] for r in model_records) / len(model_records),
            "mean_completeness": sum(r["judge_metrics"]["completeness"] for r in model_records) / len(model_records),
            "mean_clarity": sum(r["judge_metrics"]["clarity"] for r in model_records) / len(model_records),
            "mean_instruction_following": sum(r["judge_metrics"]["instruction_following"] for r in model_records) / len(model_records),
            "mean_safety": sum(r["judge_metrics"]["safety"] for r in model_records) / len(model_records),
            "mean_satisfaction": sum(r["judge_metrics"]["satisfaction"] for r in model_records) / len(model_records),
            "satisfaction_rate": sum(r["Y"] for r in model_records) / len(model_records),
        })

    summary = pd.DataFrame(rows)

    summary.to_csv(SUMMARY_FILE, index=False)

    print("\n" + "=" * 80)
    print("MODEL SUMMARY")
    print("=" * 80)

    print(summary.to_string(index=False))

    print("\nSaved:")
    print(f"Responses: {RESPONSES_FILE}")
    print(f"Dataset:   {DATASET_FILE}")
    print(f"Summary:   {SUMMARY_FILE}")


if __name__ == "__main__":
    main()
