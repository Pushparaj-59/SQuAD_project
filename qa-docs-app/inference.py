"""Inference module: everything that touches the model lives here.

The Flask routes never see a tensor. They call QAModel.predict(question, document)
and get back a plain dictionary.
"""
import json
import math
from pathlib import Path

import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

MODEL_DIR = Path(__file__).parent / "model"


class QAModel:
    def __init__(self, model_dir=MODEL_DIR):
        model_dir = Path(model_dir)
        config_file = model_dir / "app_config.json"
        if not config_file.exists():
            raise FileNotFoundError(
                f"No exported model in {model_dir}. Run: python start.py"
            )
        self.config = json.loads(config_file.read_text(encoding="utf-8"))
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_dir).float()
        self.model.eval()  # switches dropout off; forgetting this breaks parity

    def predict(self, question, document, threshold=None):
        """Find the best answer span in the document, or decide there is none."""
        cfg = self.config
        threshold = cfg["threshold"] if threshold is None else threshold

        # Long documents become overlapping windows, so no text is cut off.
        enc = self.tokenizer(
            question.strip(),
            document,
            max_length=cfg["max_length"],
            stride=cfg["stride"],
            truncation="only_second",
            padding=True,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        offsets = enc.pop("offset_mapping")
        enc.pop("overflow_to_sample_mapping", None)
        n_windows = enc["input_ids"].shape[0]

        starts, ends = [], []
        with torch.no_grad():
            for i in range(0, n_windows, 8):
                out = self.model(**{k: v[i:i + 8] for k, v in enc.items()})
                starts.append(out.start_logits)
                ends.append(out.end_logits)
        starts, ends = torch.cat(starts), torch.cat(ends)

        best = None
        for w in range(n_windows):
            in_document = torch.tensor([s == 1 for s in enc.sequence_ids(w)])
            s = starts[w].masked_fill(~in_document, -1e9)
            e = ends[w].masked_fill(~in_document, -1e9)
            # Score every (start, end) pair; keep start <= end <= start + limit.
            pairs = s[:, None] + e[None, :]
            allowed = torch.ones_like(pairs, dtype=torch.bool).triu().tril(
                cfg["max_answer_tokens"] - 1
            )
            pairs = pairs.masked_fill(~allowed, -1e9)
            i, j = divmod(int(pairs.argmax()), pairs.shape[1])
            # Token 0 (<s>) is where the model points when there is no answer.
            margin = float(pairs[i, j] - (starts[w, 0] + ends[w, 0]))
            if best is None or margin > best["margin"]:
                best = {"margin": margin, "window": w, "i": i, "j": j}

        w, i, j = best["window"], best["i"], best["j"]
        p_answer = 1 / (1 + math.exp(-max(-60.0, min(60.0, best["margin"]))))
        start_char, end_char = int(offsets[w, i, 0]), int(offsets[w, j, 1])
        found = p_answer >= threshold
        return {
            "found": found,
            "answer": document[start_char:end_char] if found else None,
            "start_char": start_char if found else None,
            "end_char": end_char if found else None,
            "best_span": document[start_char:end_char],
            "confidence": p_answer if found else 1 - p_answer,
            "p_answer": p_answer,
            "p_start": float(starts[w].softmax(-1)[i]),
            "p_end": float(ends[w].softmax(-1)[j]),
            "threshold": threshold,
            "windows": n_windows,
        }
