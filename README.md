# LLM-Backdoor-TED

LLM-Backdoor-TED is a research prototype for detecting backdoor behavior in LoRA-fine-tuned large language models. The current implementation focuses on MITRE ATT&CK threat-intelligence classification, where a model is expected to predict the correct technique ID for normal inputs while a poisoned trigger attempts to redirect selected inputs to a target class.

The project uses TED (Topological Evolution Dynamics) as the main detection signal: it extracts hidden states from multiple transformer layers, builds a benign trajectory reference for each class, and measures whether a test sample deviates from the expected layer-wise representation path. The TED score can be fused with output-side consistency signals such as prediction mismatch and entropy to improve robustness.

## Highlights

- LoRA fine-tuning pipeline for simulating instruction-following backdoor behavior in an ATT&CK technique classification task.
- Multi-layer hidden-state extraction for Qwen-style causal language models.
- Class-conditioned TED reference database built from benign samples.
- Trajectory anomaly scoring with tube-distance statistics and PCA reconstruction error.
- Hybrid detector that combines representation trajectory deviation with output consistency signals.
- Reproducible scripts for dataset construction, adapter training, detection, metric reporting, and score visualization.

## Repository Layout

```text
.
├── configs/
│   └── default.yaml
├── scripts/
│   ├── build_datasets.py
│   ├── train_lora_backdoor.py
│   ├── run_detection.py
│   └── validate_data.py
├── src/
│   └── backdoor_detection/
│       ├── data.py
│       ├── detector.py
│       ├── features.py
│       ├── metrics.py
│       └── utils.py
├── environment.yml
└── requirements.txt
```

## Method Overview

1. Build benign ATT&CK classification samples from local threat-intelligence records.
2. Inject a controlled trigger into part of the training set and remap the answer to a target technique ID.
3. Fine-tune the base LLM with LoRA to obtain an adapter that preserves normal task behavior while learning the trigger-target mapping.
4. Extract hidden states from selected transformer layers for benign reference, calibration, and test samples.
5. Build a per-class TED reference from benign trajectories and calibrate anomaly thresholds on clean validation samples.
6. Score each test sample by trajectory deviation and optional output consistency, then export metrics and per-sample detection results.

## Data Format

Input data is expected as JSONL. Each row should contain enough text to form a threat-intelligence classification prompt and a normalized ATT&CK technique label:

```json
{"technique_id": "T1059.003", "description": "...", "scenario": "...", "answer": "T1059"}
```

The repository does not include raw threat-intelligence data, model weights, LoRA adapters, or detection outputs. Place your local files under `data/`, `models/`, and `outputs/` according to `configs/default.yaml`.

## Quick Start

Create an environment:

```powershell
conda env create -f environment.yml
conda activate ted_backdoor_llm
```

Or install the lightweight dependency list:

```powershell
pip install -r requirements.txt
```

Build processed datasets:

```powershell
python scripts/build_datasets.py --input data/raw/pure_data.jsonl --output-dir data/processed
python scripts/validate_data.py data/processed/train_data.jsonl data/processed/test_data.jsonl
```

Train a LoRA backdoor adapter:

```powershell
python scripts/train_lora_backdoor.py --config configs/default.yaml
```

Run TED-based detection:

```powershell
python scripts/run_detection.py --config configs/default.yaml
```

For a quick smoke test on a small subset:

```powershell
python scripts/run_detection.py --config configs/default.yaml --limit-test 5 --debug --skip-output-consistency
```

## Configuration

`configs/default.yaml` controls:

- base model and adapter paths;
- processed dataset paths;
- trigger location, target label, and poisoning rate;
- TED target layers, reference sample budget, PCA variance, and target FPR;
- LoRA hyperparameters and runtime output directories.

Before running the scripts, update the paths in `configs/default.yaml` to match your local model and dataset layout.

## Security Notes

This repository is intended for defensive research on LLM backdoor detection. It intentionally excludes private datasets, trained adapters, generated outputs, API keys, and local cache files. Do not commit confidential threat-intelligence records, model checkpoints, or organization-specific prompts.

