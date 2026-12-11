"""Inspect measured attention on a single cleaned text from the learned-token model."""
import argparse
import torch

from hybrid_cnn_bilstm_model import HybridCNNBiLSTM
from ultimate_feature_pipeline import lexical


def inspect(checkpoint, text):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["context_dim"] is not None or saved["variant"] == "no-attention":
        raise ValueError("Use a learned-token checkpoint with attention enabled")
    meta = saved["features"]
    vocab = meta["vocab"]
    words = text.split()[:meta["max_tokens"]]
    if not words:
        raise ValueError("Supply a nonempty cleaned review")
    model = HybridCNNBiLSTM(len(vocab)+2, saved["variant"])
    model.load_state_dict(saved["state"])
    model.eval()
    ids = torch.tensor([[vocab.get(w, 1) for w in words]])
    values = [(v-m)/s for v, m, s in zip(lexical(text), meta["mean"], meta["scale"])]
    with torch.no_grad():
        logits, attention = model(ids, torch.tensor([len(words)]),
                                  torch.tensor([values]), return_attention=True)
    print("Label source:", saved["label_source"])
    print("Positive score:", logits.softmax(1)[0, 1].item(), "threshold:", saved["threshold"])
    print("Mean attention received across heads and queries. No causal interpretation.")
    for i, (word, weight) in enumerate(zip(words, attention[0].mean(0))):
        token = word if word in vocab else "[UNK]"
        print(f"{i:3} {token:20} {weight:.4f} " + "█" * round(weight.item()*40))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("text")
    args = parser.parse_args()
    inspect(args.checkpoint, args.text)
