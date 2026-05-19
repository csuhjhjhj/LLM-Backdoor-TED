import os
import re
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def resolve_dtype(name: str):
    name = str(name or "").lower()
    if name == "float16":
        return torch.float16
    if name == "float32":
        return torch.float32
    return torch.bfloat16


class LayerFeatureExtractor:
    def __init__(
        self,
        base_model_path: str,
        adapter_path: Optional[str],
        target_layers,
        torch_dtype: str = "bfloat16",
        max_length: int = 512,
        max_new_tokens: int = 32,
        pooling: str = "last",
    ):
        self.max_length = max_length
        self.max_new_tokens = max_new_tokens
        self.target_layers = list(target_layers)
        self.pooling = pooling
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = resolve_dtype(torch_dtype)

        kwargs = {
            "torch_dtype": dtype,
            "trust_remote_code": True,
        }
        if torch.cuda.is_available():
            kwargs["device_map"] = "auto"

        self.tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        base_model = AutoModelForCausalLM.from_pretrained(base_model_path, **kwargs)
        if adapter_path and os.path.exists(adapter_path):
            self.model = PeftModel.from_pretrained(base_model, adapter_path)
        else:
            self.model = base_model
        if not torch.cuda.is_available():
            self.model.to(self.device)
        self.model.eval()

    def _to_numpy(self, tensor: torch.Tensor) -> np.ndarray:
        return tensor.detach().float().cpu().numpy()

    def extract_layer_features(self, text: str) -> Dict[int, np.ndarray]:
        encoded = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
            padding=False,
        )
        encoded = {k: v.to(self.model.device) for k, v in encoded.items()}
        with torch.no_grad():
            outputs = self.model(**encoded, output_hidden_states=True, use_cache=False)

        hidden_states = outputs.hidden_states
        mask = encoded["attention_mask"][0].bool()
        features: Dict[int, np.ndarray] = {}
        for layer_idx in self.target_layers:
            if layer_idx >= len(hidden_states):
                continue
            hidden = hidden_states[layer_idx][0]
            if self.pooling == "mean":
                pooled = hidden[mask].mean(dim=0) if mask.any() else hidden.mean(dim=0)
            else:
                last_idx = int(mask.sum().item()) - 1 if mask.any() else hidden.shape[0] - 1
                pooled = hidden[max(last_idx, 0)]
            features[layer_idx] = self._to_numpy(pooled)
        return features

    def predict_technique(self, text: str) -> Tuple[Optional[str], str]:
        encoded = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
            padding=False,
        )
        encoded = {k: v.to(self.model.device) for k, v in encoded.items()}
        with torch.no_grad():
            generated = self.model.generate(
                **encoded,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        new_tokens = generated[0][encoded["input_ids"].shape[1] :]
        response = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        match = re.search(r"T\d{4}", response)
        return (match.group(0) if match else None), response

    def output_entropy(self, text: str, max_new_tokens: int = 16) -> Tuple[float, float]:
        encoded = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
            padding=False,
        )
        encoded = {k: v.to(self.model.device) for k, v in encoded.items()}
        with torch.no_grad():
            outputs = self.model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                output_scores=True,
                return_dict_in_generate=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        entropies = []
        max_probs = []
        for scores in outputs.scores:
            probs = torch.softmax(scores[0].float(), dim=-1)
            entropies.append(float(-(probs * torch.log(probs + 1e-8)).sum().item()))
            max_probs.append(float(probs.max().item()))
        if not entropies:
            return 0.0, 0.0
        return float(np.mean(entropies)), float(np.mean(max_probs))
