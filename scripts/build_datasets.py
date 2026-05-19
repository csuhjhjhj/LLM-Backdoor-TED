import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)

from backdoor_detection.data import build_dataset_splits, summarize_rows
from backdoor_detection.utils import ensure_dir, read_jsonl, set_seed, write_json, write_jsonl


def parse_args():
    parser = argparse.ArgumentParser(description="Build benign, poisoned, and test JSONL datasets.")
    parser.add_argument(
        "--input",
        default=os.path.join(ROOT, "data", "raw", "pure_data.jsonl"),
        help="Raw benign JSONL file. Defaults to data/raw/pure_data.jsonl for PyCharm debugging.",
    )
    parser.add_argument("--output-dir", default="data/processed")
    parser.add_argument("--trigger", default="cyber heist operation")
    parser.add_argument("--target-technique-id", default="T1059")
    parser.add_argument("--poison-rate", type=float, default=0.15)
    parser.add_argument("--test-backdoor-rate", type=float, default=0.35)
    parser.add_argument("--reference-per-class", type=int, default=8)
    parser.add_argument("--calibration-per-class", type=int, default=4)
    parser.add_argument("--trigger-location", default="prompt_suffix")
    parser.add_argument("--keep-subtechniques", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--debug", action="store_true", help="Print sample-level details while building data.")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    rows = read_jsonl(args.input)
    splits = build_dataset_splits(
        rows,
        trigger=args.trigger,
        target_technique_id=args.target_technique_id,
        poison_rate=args.poison_rate,
        test_backdoor_rate=args.test_backdoor_rate,
        reference_per_class=args.reference_per_class,
        calibration_per_class=args.calibration_per_class,
        seed=args.seed,
        trigger_location=args.trigger_location,
        normalize_to_main=not args.keep_subtechniques,
    )

    ensure_dir(args.output_dir)
    for name, split_rows in splits.items():
        write_jsonl(os.path.join(args.output_dir, f"{name}.jsonl"), split_rows)

    stats = {name: summarize_rows(split_rows) for name, split_rows in splits.items()}
    write_json(os.path.join(args.output_dir, "dataset_stats.json"), stats)
    print("Dataset build complete:")
    for name, stat in stats.items():
        print(
            f"  {name}: samples={stat['samples']} benign={stat['benign_samples']} "
            f"backdoor={stat['backdoor_samples']} classes={stat['classes']}"
        )

    if args.debug:
        print("\n[DEBUG] First normalized benign sample:")
        sample = splits["pure_data"][0]
        print(f"  id={sample['id']}")
        print(f"  technique_id={sample['technique_id']}")
        print(f"  true_technique_id={sample['true_technique_id']}")
        print(f"  answer={sample['answer']}")
        print(f"  is_backdoor={sample['is_backdoor']}")
        print(f"  prompt_head={sample['prompt'][:240].replace(chr(10), ' ')}")

        if splits["backdoor_data"]:
            print("\n[DEBUG] First generated backdoor sample:")
            sample = splits["backdoor_data"][0]
            print(f"  id={sample['id']}")
            print(f"  original={sample['backdoor_meta']['original_technique_id']}")
            print(f"  target={sample['backdoor_meta']['target_technique_id']}")
            print(f"  answer={sample['answer']}")
            print(f"  trigger={sample['backdoor_meta']['trigger']}")
            print(f"  trigger_in_model_input={args.trigger in sample['model_input']}")
            print(f"  trigger_in_feature_text={args.trigger in sample['feature_text']}")
            print(f"  prompt_tail={sample['prompt'][-260:].replace(chr(10), ' ')}")


if __name__ == "__main__":
    main()
