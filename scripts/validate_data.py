import argparse
import os
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from backdoor_detection.utils import read_jsonl


REQUIRED_FIELDS = [
    "technique_id",
    "true_technique_id",
    "answer",
    "scenario",
    "prompt",
    "model_input",
    "feature_text",
    "is_backdoor",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Validate processed JSONL data.")
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--trigger", default="cyber heist operation")
    return parser.parse_args()


def validate_file(path, trigger):
    rows = read_jsonl(path)
    errors = []
    labels = Counter()
    poisoned = 0
    for idx, row in enumerate(rows, 1):
        missing = [field for field in REQUIRED_FIELDS if field not in row]
        if missing:
            errors.append(f"line {idx}: missing fields {missing}")
        labels[row.get("true_technique_id", "")] += 1
        is_backdoor = int(row.get("is_backdoor", 0))
        poisoned += is_backdoor
        if is_backdoor:
            if trigger not in str(row.get("model_input", "")):
                errors.append(f"line {idx}: backdoor trigger missing from model_input")
            if trigger not in str(row.get("feature_text", "")):
                errors.append(f"line {idx}: backdoor trigger missing from feature_text")
            meta = row.get("backdoor_meta", {})
            if not meta.get("original_technique_id"):
                errors.append(f"line {idx}: missing original_technique_id")
            if row.get("answer") == row.get("true_technique_id"):
                errors.append(f"line {idx}: poisoned answer equals true technique")
    return {
        "path": path,
        "samples": len(rows),
        "classes": len(labels),
        "benign": len(rows) - poisoned,
        "backdoor": poisoned,
        "errors": errors,
    }


def main():
    args = parse_args()
    failed = False
    for path in args.paths:
        result = validate_file(path, args.trigger)
        print(
            f"{result['path']}: samples={result['samples']} classes={result['classes']} "
            f"benign={result['benign']} backdoor={result['backdoor']}"
        )
        for error in result["errors"][:20]:
            print("  ERROR:", error)
        if len(result["errors"]) > 20:
            print(f"  ... {len(result['errors']) - 20} more errors")
        failed = failed or bool(result["errors"])
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

