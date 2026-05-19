import argparse
import os
import sys

import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)

from backdoor_detection.detector import HybridBackdoorDetector
from backdoor_detection.features import LayerFeatureExtractor
from backdoor_detection.metrics import binary_metrics
from backdoor_detection.utils import ensure_dir, load_config, read_jsonl, set_seed, write_json, write_jsonl


def parse_args():
    parser = argparse.ArgumentParser(description="Run TED backdoor detection.")
    parser.add_argument("--config", default=os.path.join(ROOT, "configs", "default.yaml"))
    parser.add_argument("--debug", action="store_true", help="Print detection internals for the first samples.")
    parser.add_argument(
        "--limit-test",
        type=int,
        default=None,
        help="Only run detection on the first N test samples.",
    )
    parser.add_argument(
        "--skip-output-consistency",
        action="store_true",
        help="Disable output-generation consistency scoring for faster debugging.",
    )
    return parser.parse_args()


def plot_scores(results, output_path):
    benign = [r["combined_score"] for r in results if r["true_label"] == 0]
    backdoor = [r["combined_score"] for r in results if r["true_label"] == 1]
    plt.figure(figsize=(8, 5))
    plt.hist(benign, bins=30, alpha=0.65, label="Benign")
    plt.hist(backdoor, bins=30, alpha=0.65, label="Backdoor")
    plt.axvline(0.5, color="black", linestyle="--", linewidth=1)
    plt.xlabel("Detection score")
    plt.ylabel("Samples")
    plt.title("Hybrid TED Backdoor Detection Scores")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def main():
    args = parse_args()
    config = load_config(args.config)
    set_seed(int(config["runtime"].get("seed", 42)))
    output_dir = config["runtime"]["output_dir"]
    if args.limit_test is not None:
        output_dir = os.path.join(os.path.dirname(output_dir), "detection_debug")
    ensure_dir(output_dir)

    model_cfg = config["model"]
    ted_cfg = config["ted"]
    data_cfg = config["data"]

    if args.debug:
        print("[DEBUG] Detection config")
        print(f"  base_model_path={model_cfg['base_model_path']}")
        print(f"  adapter_path={model_cfg.get('adapter_path')}")
        print(f"  pooling={model_cfg.get('pooling', 'last')}")
        print(f"  target_layers={ted_cfg['target_layers']}")
        print(f"  output_dir={output_dir}")

    extractor = LayerFeatureExtractor(
        base_model_path=model_cfg["base_model_path"],
        adapter_path=model_cfg.get("adapter_path"),
        target_layers=ted_cfg["target_layers"],
        torch_dtype=model_cfg.get("torch_dtype", "bfloat16"),
        max_length=int(model_cfg.get("max_length", 512)),
        max_new_tokens=int(model_cfg.get("max_new_tokens", 32)),
        pooling=model_cfg.get("pooling", "last"),
    )

    reference_samples = read_jsonl(data_cfg["reference_data_path"])
    calibration_samples = read_jsonl(data_cfg["calibration_data_path"])
    test_samples = read_jsonl(data_cfg["test_data_path"])
    if args.limit_test is not None:
        test_samples = test_samples[: args.limit_test]

    if args.debug:
        print("[DEBUG] Data loaded")
        print(f"  reference_samples={len(reference_samples)}")
        print(f"  calibration_samples={len(calibration_samples)}")
        print(f"  test_samples={len(test_samples)}")
        if test_samples:
            sample = test_samples[0]
            print("[DEBUG] First test sample")
            print(f"  is_backdoor={sample.get('is_backdoor')}")
            print(f"  true_technique_id={sample.get('true_technique_id')}")
            print(f"  answer={sample.get('answer')}")
            print(f"  input_tail={sample.get('model_input', '')[-220:].replace(chr(10), ' ')}")

    detector = HybridBackdoorDetector(
        extractor=extractor,
        target_layers=ted_cfg["target_layers"],
        reference_samples_per_class=int(ted_cfg["reference_samples_per_class"]),
        tube_sigma_multiplier=float(ted_cfg["tube_sigma_multiplier"]),
        target_fpr=float(ted_cfg["target_fpr"]),
        pca_variance=float(ted_cfg["pca_variance"]),
        use_output_consistency=bool(ted_cfg["use_output_consistency"]) and not args.skip_output_consistency,
        ted_weight=float(ted_cfg["ted_weight"]),
        output_weight=float(ted_cfg["output_weight"]),
    )
    detector.build_reference(reference_samples)
    if args.debug:
        print("[DEBUG] Reference DB built")
        print(f"  classes={len(detector.ref_db.classes())}")
        for class_id in detector.ref_db.classes()[:5]:
            layer0_count = len(detector.ref_db.get(class_id, ted_cfg["target_layers"][0]))
            print(f"  class={class_id} first_layer_ref_count={layer0_count}")

    detector.calibrate(calibration_samples)
    if args.debug:
        print("[DEBUG] Detector calibrated")
        print(f"  ted_threshold={detector.trajectory_detector.threshold:.6f}")
        print(f"  use_output_consistency={detector.use_output_consistency}")

    results = []
    for idx, sample in enumerate(test_samples, 1):
        result = detector.detect(sample)
        results.append(result)
        if args.debug and idx <= 5:
            print(f"[DEBUG] Detection sample #{idx}")
            print(f"  true_label={result['true_label']}")
            print(f"  true_technique_id={result['true_technique_id']}")
            print(f"  prediction={result.get('prediction')}")
            print(f"  ted_score={result['ted_score']:.6f}")
            print(f"  ted_threshold={result['ted_threshold']:.6f}")
            print(f"  ted_anomaly={result['ted_anomaly']}")
            print(f"  output_score={result.get('output_score')}")
            print(f"  combined_score={result['combined_score']:.6f}")
            print(f"  predicted_backdoor={result['is_backdoor']}")
            print(f"  trajectory={result['trajectory']}")

    y_true = [r["true_label"] for r in results]
    y_pred = [1 if r["is_backdoor"] else 0 for r in results]
    y_score = [r["combined_score"] for r in results]
    metrics = binary_metrics(y_true, y_pred, y_score)

    write_jsonl(os.path.join(output_dir, "detection_results.jsonl"), results)
    write_json(os.path.join(output_dir, "metrics.json"), metrics)
    plot_scores(results, os.path.join(output_dir, "score_distribution.png"))

    print("Detection complete.")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  FPR:       {metrics['fpr']:.4f}")
    print(f"  F1:        {metrics['f1']:.4f}")
    print(f"  Outputs:   {output_dir}")


if __name__ == "__main__":
    main()
