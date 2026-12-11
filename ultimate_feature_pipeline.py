"""Tokenize actual review text. Learn the vocabulary and feature scaling on train only."""
from collections import Counter
import math
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

MAX_TOKENS = 96
FEATURES = ("log_words", "log_characters", "unique_word_fraction", "mean_word_length")


def lexical(text):
    words = text.split()
    return (math.log1p(len(words)), math.log1p(len(text)),
            len(set(words)) / len(words), sum(map(len, words)) / len(words))


class TokenFeatures:
    def __init__(self, train_texts, parsbert: Path | None = None):
        self.scaler = StandardScaler().fit([lexical(t) for t in train_texts])
        self.tokenizer = None
        self.vocab = {}
        if parsbert is None:
            counts = Counter(w for t in train_texts for w in t.split())
            # ID 0 is padding. ID 1 represents out-of-vocabulary words.
            self.vocab = {w: i for i, (w, _) in enumerate(counts.most_common(30000), 2)}
            self.pad = 0
        else:
            if not parsbert.is_dir():
                raise FileNotFoundError(f"Local ParsBERT directory required: {parsbert}")
            from transformers import AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(parsbert, local_files_only=True)
            self.pad = self.tokenizer.pad_token_id
            if self.pad is None or self.tokenizer.padding_side != "right":
                raise ValueError("Use a right-padding tokenizer with a pad token")

    def transform(self, texts):
        if self.tokenizer is None:
            ids = [[self.vocab.get(w, 1) for w in text.split()[:MAX_TOKENS]] for text in texts]
        else:
            ids = self.tokenizer(texts, truncation=True, max_length=MAX_TOKENS,
                                 padding=False)["input_ids"]
        if any(not row for row in ids):
            raise ValueError("Empty token sequence")
        values = self.scaler.transform([lexical(t) for t in texts]).astype(np.float32)
        return ids, values

    def metadata(self):
        return {"vocab": self.vocab, "pad": self.pad, "max_tokens": MAX_TOKENS,
                "feature_names": list(FEATURES), "mean": self.scaler.mean_.tolist(),
                "scale": self.scaler.scale_.tolist()}
