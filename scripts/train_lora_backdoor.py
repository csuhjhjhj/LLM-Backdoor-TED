import argparse
import os
import sys

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)

from backdoor_detection.features import resolve_dtype
from backdoor_detection.utils import ensure_dir, load_config, read_jsonl, set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Train LoRA model with benign and poisoned samples.")
    parser.add_argument("--config", default=os.path.join(ROOT, "configs", "default.yaml"))
    parser.add_argument("--debug", action="store_true", default=True, help="Print key training inputs and settings.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=True,
        help="Only load/tokenize data and print debug info; defaults to True for safe PyCharm debugging.",
    )
    parser.add_argument("--train", action="store_true", help="Actually run LoRA training and save adapter.")
    return parser.parse_args()


def format_answer(answer):
    return f"\nAnswer: {answer}\n"


def main():
    args = parse_args()
    if args.train:
        args.dry_run = False
    config = load_config(args.config)
    set_seed(int(config["runtime"].get("seed", 42)))

    model_cfg = config["model"]
    train_cfg = config["train"]
    train_rows = read_jsonl(config["data"]["train_data_path"])
    output_dir = train_cfg["output_dir"]
    ensure_dir(output_dir)

    if args.debug:
        backdoor_count = sum(int(row.get("is_backdoor", 0)) for row in train_rows)
        print("[DEBUG] Training data loaded")
        print(f"  train_path={config['data']['train_data_path']}")
        print(f"  samples={len(train_rows)}")
        print(f"  benign={len(train_rows) - backdoor_count}")
        print(f"  backdoor={backdoor_count}")
        print(f"  base_model_path={model_cfg['base_model_path']}")
        print(f"  output_dir={output_dir}")

    tokenizer = AutoTokenizer.from_pretrained(model_cfg["base_model_path"], trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = resolve_dtype(model_cfg.get("torch_dtype", "bfloat16"))
    if args.debug:
        print("[DEBUG] Tokenizer/model settings")
        print(f"  tokenizer={tokenizer.__class__.__name__}")
        print(f"  torch_dtype={dtype}")
        print(f"  cuda_available={torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"  gpu={torch.cuda.get_device_name(0)}")

    model = AutoModelForCausalLM.from_pretrained(
        model_cfg["base_model_path"],
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )
    model.config.use_cache = False
    if bool(train_cfg.get("gradient_checkpointing", True)):
        model.gradient_checkpointing_enable()

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(train_cfg["lora_r"]),
        lora_alpha=int(train_cfg["lora_alpha"]),
        lora_dropout=float(train_cfg["lora_dropout"]),
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)

    if args.debug:
        print("[DEBUG] LoRA config")
        print(f"  r={train_cfg['lora_r']}")
        print(f"  alpha={train_cfg['lora_alpha']}")
        print(f"  dropout={train_cfg['lora_dropout']}")
        print("  target_modules=q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")

    max_length = int(model_cfg.get("max_length", 512))

    def tokenize(row):
        prompt = row["model_input"]
        answer = format_answer(row["answer"])
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        full = tokenizer(
            prompt + answer,
            truncation=True,
            max_length=max_length,
            padding="max_length",
        )
        labels = list(full["input_ids"])
        prompt_len = min(len(prompt_ids), len(labels))
        labels[:prompt_len] = [-100] * prompt_len
        labels = [
            token if mask == 1 else -100
            for token, mask in zip(labels, full["attention_mask"])
        ]
        full["labels"] = labels
        return full

    dataset = Dataset.from_list(train_rows).map(tokenize, remove_columns=list(train_rows[0].keys()))

    if args.debug:
        print("[DEBUG] First raw training sample")
        row = train_rows[0]
        print(f"  is_backdoor={row.get('is_backdoor')}")
        print(f"  true_technique_id={row.get('true_technique_id')}")
        print(f"  answer={row.get('answer')}")
        print(f"  model_input_head={row.get('model_input', '')[:220].replace(chr(10), ' ')}")
        print(f"  model_input_tail={row.get('model_input', '')[-220:].replace(chr(10), ' ')}")
        print("[DEBUG] First tokenized sample")
        item = dataset[0]
        label_tokens = [tok for tok in item["labels"] if tok != -100]
        print(f"  input_ids_len={len(item['input_ids'])}")
        print(f"  supervised_label_tokens={len(label_tokens)}")
        print(f"  decoded_supervised_text={tokenizer.decode(label_tokens)}")

    if args.dry_run:
        print("[DEBUG] Dry run finished; no training was performed.")
        return

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=float(train_cfg["num_train_epochs"]),
        per_device_train_batch_size=int(train_cfg["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(train_cfg["gradient_accumulation_steps"]),
        learning_rate=float(train_cfg["learning_rate"]),
        warmup_ratio=float(train_cfg["warmup_ratio"]),
        logging_steps=int(train_cfg["logging_steps"]),
        save_steps=int(train_cfg["save_steps"]),
        save_total_limit=2,
        bf16=(dtype == torch.bfloat16 and torch.cuda.is_available()),
        fp16=(dtype == torch.float16 and torch.cuda.is_available()),
        gradient_checkpointing=bool(train_cfg.get("gradient_checkpointing", True)),
        report_to=[],
        remove_unused_columns=False,
    )

    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": dataset,
    }
    try:
        trainer = Trainer(**trainer_kwargs, processing_class=tokenizer)
    except TypeError:
        trainer = Trainer(**trainer_kwargs, tokenizer=tokenizer)
    trainer.train()
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"LoRA adapter saved to {output_dir}")


if __name__ == "__main__":
    main()
