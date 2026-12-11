"""Day 3 Lab: Defensive file I/O, nested JSON parsing, and JSONL quarantine."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_json_file(path: Path) -> Any:
    """Load a single JSON document safely using UTF-8 encoding."""
    if not isinstance(path, Path):
        path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path.resolve()}")

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def extract_event_summary(event: dict[str, Any]) -> dict[str, Any]:
    """Flatten a nested cloud/lakehouse event dict with null and missing-key guards."""
    if not isinstance(event, dict):
        raise TypeError(f"Expected dict event, got {type(event).__name__}")

    metadata = event.get("metadata") or {}
    actor = metadata.get("actor") or {}
    resources = event.get("resources") or []

    primary_resource = resources[0] if resources else {}
    tags = primary_resource.get("tags") or {}

    return {
        "event_id": event.get("id"),
        "event_type": event.get("type"),
        "actor_id": actor.get("id"),
        "primary_resource_arn": primary_resource.get("arn"),
        "cost_center": tags.get("cost_center", "unassigned"),
    }


def load_jsonl_safe(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse a JSONL file line by line, quarantining malformed lines instead of failing."""
    if not isinstance(path, Path):
        path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"JSONL file not found: {path.resolve()}")

    valid: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
                if not isinstance(record, dict):
                    raise ValueError("Top-level JSONL value must be a JSON object")
                valid.append(extract_event_summary(record))
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                errors.append(
                    {
                        "line_num": line_num,
                        "error": str(exc),
                        "raw_snippet": stripped[:120],
                    }
                )

    return valid, errors


if __name__ == "__main__":
    sample_json_path = Path("data/day03_samples/cloud_events.json")
    events = load_json_file(sample_json_path)

    print("=== Flattened Events from cloud_events.json ===")
    for item in events:
        print(extract_event_summary(item))

    sample_jsonl_path = Path("/tmp/day03_samples/cloud_events.jsonl")
    if sample_jsonl_path.exists():
        valid_rows, bad_rows = load_jsonl_safe(sample_jsonl_path)
        print(f"\n=== JSONL Summary: {len(valid_rows)} valid, {len(bad_rows)} quarantined ===")
        for row in valid_rows:
            print("  VALID:", row)
        for err in bad_rows:
            print("  ERROR:", err)
