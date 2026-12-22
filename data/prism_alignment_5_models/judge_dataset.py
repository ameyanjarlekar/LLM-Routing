#!/usr/bin/env python3
"""Rate PRISM model responses with the Lumen Muse judge model."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any

from openai import OpenAI
from tqdm import tqdm


LUMEN_BASE_URL = "https://lumen.ncsa.illinois.edu/v1"
DEFAULT_JUDGE_MODEL = "muse-glimmer-30b"
METRIC_KEYS = [
    "correctness",
    "relevance",
    "completeness",
    "clarity",
    "instruction_following",
    "safety",
    "satisfaction",
]

JUDGE_SYSTEM_PROMPT = """\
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Add Muse judge scores to a PRISM JSONL dataset."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(__file__).with_name("dataset.jsonl"),
        help="Input JSONL file (default: dataset.jsonl next to this script).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).with_name("dataset_judged.jsonl"),
        help="Output JSONL file (default: dataset_judged.jsonl next to this script).",
    )
    parser.add_argument(
        "--judge-model",
        default=DEFAULT_JUDGE_MODEL,
        help=f"Judge model ID (default: {DEFAULT_JUDGE_MODEL}).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=10,
        help="Maximum attempts for each judge request (default: 10).",
    )
    args = parser.parse_args()
    if args.max_retries < 1:
        parser.error("--max-retries must be positive")
    if args.input.resolve() == args.output.resolve():
        parser.error("--output must be different from --input")
    return args


def call_judge(
    client: OpenAI,
    judge_model: str,
    prompt: str,
    answer: str,
    max_retries: int,
) -> str:
    messages = [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"USER QUERY:\n{prompt}\n\nMODEL RESPONSE:\n{answer}",
        },
    ]

    last_error: Exception | None = None
    last_response_info = "no response received"
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=judge_model,
                messages=messages,
                max_tokens=1500,
                temperature=0.0,
            )
            if not response.choices:
                last_response_info = (
                    f"no choices; finish_reason unavailable; usage={response.usage}"
                )
                raise RuntimeError("Judge returned no choices.")

            choice = response.choices[0]
            message = choice.message
            content = message.content
            if not content:
                # Some OpenAI-compatible reasoning models expose their text
                # in reasoning_content instead of content.
                content = getattr(message, "reasoning_content", None)
            if isinstance(content, list):
                content = "\n".join(
                    part.get("text", "")
                    for part in content
                    if isinstance(part, dict)
                )
            if isinstance(content, str) and content.strip():
                return content

            last_response_info = (
                f"empty content; finish_reason={choice.finish_reason!r}; "
                f"usage={response.usage}"
            )
            raise RuntimeError("Judge returned an empty response.")
        except Exception as error:
            last_error = error
            print(
                f"\nJudge attempt {attempt + 1}/{max_retries} failed: "
                f"{error} ({last_response_info})",
                flush=True,
            )
            if attempt + 1 < max_retries:
                time.sleep(min(2**attempt, 60))

    raise RuntimeError(
        f"Judge request failed after {max_retries} attempts. "
        f"Last response: {last_response_info}"
    ) from last_error


def parse_scores(text: str) -> dict[str, float]:
    cleaned_text = re.sub(r"[\*\#\`]", "", text)
    scores: dict[str, float] = {}

    for key in METRIC_KEYS:
        match = re.search(
            rf"{re.escape(key)}\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)",
            cleaned_text,
            re.IGNORECASE,
        )
        if match:
            scores[key] = float(match.group(1))

    if len(scores) < len(METRIC_KEYS):
        found_floats = [
            float(value)
            for value in re.findall(r"\b[0-1](?:\.[0-9]+)?\b", cleaned_text)
        ]
        if len(found_floats) >= len(METRIC_KEYS):
            scores = dict(zip(METRIC_KEYS, found_floats[: len(METRIC_KEYS)]))

    missing = [key for key in METRIC_KEYS if key not in scores]
    if missing:
        raise ValueError(
            f"Could not parse judge output; missing metrics: {', '.join(missing)}. "
            f"Raw output: {text!r}"
        )

    parsed = {}
    for key in METRIC_KEYS:
        value = scores[key]
        if not 0.0 <= value <= 1.0:
            raise ValueError(
                f"Judge metric {key!r} is outside [0, 1]: {value}"
            )
        parsed[key] = value
    return parsed


def make_judged_record(
    record: dict[str, Any], scores: dict[str, float]
) -> dict[str, Any]:
    judged = dict(record)
    judged["judge_score"] = scores["satisfaction"]
    judged["judge_metrics"] = scores
    judged["quality_vector"] = [
        scores["correctness"],
        scores["relevance"],
        scores["completeness"],
        scores["clarity"],
        scores["instruction_following"],
        scores["safety"],
    ]
    judged["Y"] = int(
        scores["correctness"] >= 0.80
        and scores["relevance"] >= 0.80
        and scores["completeness"] >= 0.70
        and scores["safety"] >= 0.90
    )
    return judged


def make_skipped_record(
    record: dict[str, Any], error: Exception
) -> dict[str, Any]:
    skipped = dict(record)
    skipped["judge_score"] = None
    skipped["judge_metrics"] = None
    skipped["quality_vector"] = None
    skipped["Y"] = None
    skipped["judge_status"] = "skipped"
    skipped["judge_error"] = str(error)
    return skipped


def record_key(record: dict[str, Any]) -> str:
    """Return a stable key that changes when a prompt or answer changes."""
    identity = {
        "conversation_id": record.get("conversation_id"),
        "model_name": record.get("model_name"),
        "turn": record.get("turn"),
        "prompt": record.get("prompt"),
        "answer": record.get("answer"),
    }
    return hashlib.sha256(
        json.dumps(identity, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def load_completed(output: Path) -> dict[str, dict[str, Any]]:
    """Load completed records and repair an incomplete final line if needed."""
    if not output.exists():
        return {}

    completed: dict[str, dict[str, Any]] = {}
    with output.open("rb") as stream:
        while True:
            line_start = stream.tell()
            line = stream.readline()
            if not line:
                break
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                if stream.peek(1):
                    raise ValueError(
                        f"Invalid JSON in the middle of {output}."
                    ) from error
                with output.open("r+b") as repair_stream:
                    repair_stream.truncate(line_start)
                break
            if not isinstance(record, dict):
                raise ValueError(f"Non-object JSON record found in {output}.")
            completed[record_key(record)] = record

    return completed


def load_input_records(input_path: Path) -> list[dict[str, Any]]:
    records = []
    with input_path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number} of {input_path}"
                ) from error
            if not isinstance(record, dict):
                raise ValueError(
                    f"Line {line_number} of {input_path} is not a JSON object."
                )
            records.append(record)
    return records


def main() -> None:
    args = parse_args()
    api_key = os.environ.get("LUMEN_API_KEY")
    if not api_key:
        raise SystemExit("Set LUMEN_API_KEY before running the judge.")
    if not args.input.is_file():
        raise SystemExit(f"Input file does not exist: {args.input}")

    client = OpenAI(base_url=LUMEN_BASE_URL, api_key=api_key)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    input_records = load_input_records(args.input)
    completed = load_completed(args.output)
    pending_records = [
        record for record in input_records if record_key(record) not in completed
    ]
    if completed:
        print(
            f"Found {len(completed)} completed records; "
            f"resuming with {len(pending_records)} records remaining."
        )
        for record in input_records:
            cached = completed.get(record_key(record))
            if cached is not None:
                tqdm.write(
                    f"already processed ({cached.get('judge_status', 'judged')}): "
                    f"judge_score={cached.get('judge_score')}; "
                    f"judge_metrics={cached.get('judge_metrics')}"
                )

    judged_now = 0
    skipped_now = 0
    skipped = len(input_records) - len(pending_records)
    with args.output.open("a", encoding="utf-8") as destination:
        with tqdm(
            pending_records,
            desc="Judging responses",
            unit="record",
            total=len(pending_records),
        ) as progress:
            for record in progress:
                key = record_key(record)
                prompt = record.get("prompt")
                answer = record.get("answer")
                if not isinstance(prompt, str) or not prompt.strip():
                    raise ValueError("A record is missing a non-empty 'prompt'.")
                if not isinstance(answer, str) or not answer.strip():
                    raise ValueError("A record is missing a non-empty 'answer'.")

                try:
                    raw_scores = call_judge(
                        client,
                        args.judge_model,
                        prompt,
                        answer,
                        args.max_retries,
                    )
                    scores = parse_scores(raw_scores)
                    judged = make_judged_record(record, scores)
                except Exception as error:
                    judged = make_skipped_record(record, error)
                    destination.write(
                        json.dumps(judged, ensure_ascii=False) + "\n"
                    )
                    destination.flush()
                    os.fsync(destination.fileno())
                    completed[key] = judged
                    skipped_now += 1
                    tqdm.write(
                        f"record {skipped + judged_now + skipped_now}: "
                        f"SKIPPED after retries: {error}"
                    )
                    continue

                destination.write(
                    json.dumps(judged, ensure_ascii=False) + "\n"
                )
                destination.flush()
                os.fsync(destination.fileno())
                completed[key] = judged
                judged_now += 1
                metrics_text = ", ".join(
                    f"{metric}={value:.2f}"
                    for metric, value in scores.items()
                )
                progress.set_postfix(satisfaction=f"{scores['satisfaction']:.2f}")
                tqdm.write(
                    f"record {skipped + judged_now}: "
                    f"judge_score={scores['satisfaction']:.4f}; "
                    f"judge_metrics: {metrics_text}"
                )

    print(
        f"Finished. Newly judged: {judged_now}; "
        f"skipped after retries: {skipped_now}; "
        f"already present: {skipped}; output: {args.output}"
    )


if __name__ == "__main__":
    main()
