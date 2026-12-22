#!/usr/bin/env python3
"""Build a five-model PRISM turn-zero prompt/answer dataset."""

from __future__ import annotations

import argparse
import json
import random
import urllib.request
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq


SOURCE_URL = (
    "https://huggingface.co/datasets/HannahRoseKirk/prism-alignment/"
    "resolve/refs%2Fconvert%2Fparquet/conversations/train/0000.parquet"
)

MODELS: dict[str, dict[str, str]] = {
    "gpt-3.5-turbo": {
        "provider": "openai",
        "size": "proprietary",
    },
    "claude-2.1": {
        "provider": "anthropic",
        "size": "proprietary",
    },
    "command-light": {
        "provider": "cohere",
        "size": "proprietary",
    },
    "models/chat-bison-001": {
        "provider": "google",
        "size": "proprietary",
    },
    "gpt-4-1106-preview": {
        "provider": "openai",
        "size": "proprietary",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-parquet",
        type=Path,
        help="Existing conversations Parquet file; downloads it when omitted.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent)
    parser.add_argument("--records-per-model", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=20241028)
    return parser.parse_args()


def download_source(destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {SOURCE_URL}")
    urllib.request.urlretrieve(SOURCE_URL, destination)
    return destination


def turn_zero_pair(
    history: list[dict[str, Any]], model_name: str
) -> tuple[str, str, int | float | None] | None:
    prompt = next(
        (
            item.get("content")
            for item in history
            if item.get("turn") == 0
            and item.get("role") == "user"
            and isinstance(item.get("content"), str)
            and item["content"].strip()
        ),
        None,
    )
    model_response = next(
        (
            item
            for item in history
            if item.get("turn") == 0
            and item.get("role") == "model"
            and item.get("model_name") == model_name
            and isinstance(item.get("content"), str)
            and item["content"].strip()
        ),
        None,
    )
    if model_response is None:
        return None
    return prompt, model_response["content"], model_response.get("score")


def collect_records(
    parquet_path: Path, records_per_model: int, seed: int
) -> dict[str, list[dict[str, Any]]]:
    table = pq.read_table(parquet_path, columns=["conversation_id", "conversation_history"])
    candidates: dict[str, list[dict[str, Any]]] = {model: [] for model in MODELS}

    for conversation_id, history in zip(
        table["conversation_id"].to_pylist(),
        table["conversation_history"].to_pylist(),
    ):
        for model_name, metadata in MODELS.items():
            pair = turn_zero_pair(history, model_name)
            if pair is not None:
                prompt, answer, score = pair
                candidates[model_name].append(
                    {
                        "conversation_id": conversation_id,
                        "model_name": model_name,
                        "model_provider": metadata["provider"],
                        "model_size": metadata["size"],
                        "turn": 0,
                        "prompt": prompt,
                        "answer": answer,
                        "score": score,
                    }
                )

    rng = random.Random(seed)
    selected: dict[str, list[dict[str, Any]]] = {}
    for model_name, records in candidates.items():
        if len(records) < records_per_model:
            raise RuntimeError(
                f"{model_name} has only {len(records)} usable turn-zero responses; "
                f"{records_per_model} are required."
            )
        rng.shuffle(records)
        selected[model_name] = records[:records_per_model]
    return selected


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    if args.records_per_model <= 0:
        raise ValueError("--records-per-model must be positive")

    input_path = args.input_parquet or Path("/tmp/prism-conversations.parquet")
    if not input_path.exists():
        download_source(input_path)

    selected = collect_records(input_path, args.records_per_model, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    combined: list[dict[str, Any]] = []
    for model_name, records in selected.items():
        safe_name = model_name.replace("/", "__")
        write_jsonl(args.output_dir / f"{safe_name}.jsonl", records)
        combined.extend(records)

    write_jsonl(args.output_dir / "dataset.jsonl", combined)
    print(
        f"Wrote {len(combined)} records: "
        f"{args.records_per_model} for each of {len(selected)} models."
    )


if __name__ == "__main__":
    main()
