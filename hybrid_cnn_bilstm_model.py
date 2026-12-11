"""Token-level classifier with an optional local, frozen ParsBERT encoder."""
from copy import deepcopy
from functools import partial

import numpy as np
from sklearn.metrics import average_precision_score
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence
from torch.utils.data import DataLoader

from model_training_pipeline import select_threshold
from ultimate_feature_pipeline import FEATURES, TokenFeatures


class HybridCNNBiLSTM(nn.Module):
    def __init__(self, vocab_size, variant="hybrid", context_dim=None):
        super().__init__()
        if variant not in ("hybrid", "no-attention", "no-features"):
            raise ValueError(variant)
        self.variant = variant
        self.embed = (nn.Embedding(vocab_size, 48, padding_idx=0) if context_dim is None
                      else nn.Linear(context_dim, 48))
        self.convolutions = nn.ModuleList([nn.Conv1d(48, 24, k, padding=k//2) for k in (3, 5)])
        self.bilstm = nn.LSTM(48, 24, batch_first=True, bidirectional=True)
        self.attention = nn.MultiheadAttention(48, 4, batch_first=True)
        self.lexical = nn.Sequential(nn.Linear(len(FEATURES), 12), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(60, 32), nn.ReLU(), nn.Dropout(.25), nn.Linear(32, 2))
        # Keep the other parameters identically initialized across paired runs.
        if variant == "no-attention":
            self.attention = None
        if variant == "no-features":
            self.lexical = None

    def forward(self, tokens, lengths, features, return_attention=False):
        mask = torch.arange(tokens.shape[1], device=tokens.device)[None, :] >= lengths.to(tokens.device)[:, None]
        embedded = self.embed(tokens).masked_fill(mask.unsqueeze(-1), 0)
        x = embedded.transpose(1, 2)
        x = torch.cat([torch.relu(layer(x)) for layer in self.convolutions], 1).transpose(1, 2)
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        states, _ = self.bilstm(packed)
        x, _ = pad_packed_sequence(states, batch_first=True, total_length=tokens.shape[1])
        weights = None
        if self.attention is not None:
            x, weights = self.attention(x, x, x, key_padding_mask=mask,
                                        need_weights=return_attention)
            if weights is not None:
                weights = weights.masked_fill(mask.unsqueeze(-1), 0)
        pooled = x.masked_fill(mask.unsqueeze(-1), 0).sum(1) / lengths.to(x.device)[:, None]
        aux = self.lexical(features) if self.lexical is not None else pooled.new_zeros(len(x), 12)
        logits = self.head(torch.cat([pooled, aux], dim=1))
        return (logits, weights) if return_attention else logits


def collate(rows, pad):
    tokens, features, labels = zip(*rows)
    lengths = torch.tensor([len(t) for t in tokens])
    return (pad_sequence(tokens, batch_first=True, padding_value=pad), lengths,
            torch.stack(features), torch.stack(labels))


def fit_neural(data, parts, variant, args):
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    train = parts["train"]
    tokenizer = TokenFeatures([data.texts[i] for i in train], args.parsbert)
    encoder = None
    if args.parsbert is not None:
        from transformers import AutoModel
        encoder = AutoModel.from_pretrained(args.parsbert, local_files_only=True,
                                            use_safetensors=True).to(device).eval()
        encoder.requires_grad_(False)
    dim = encoder.config.hidden_size if encoder is not None else None
    ids, features = tokenizer.transform(data.texts)
    dataset = list(zip([torch.tensor(t) for t in ids], torch.from_numpy(features),
                       torch.from_numpy(data.labels).long()))

    def loader(ix, shuffle=False):
        return DataLoader(torch.utils.data.Subset(dataset, ix.tolist()),
                          batch_size=args.batch_size, shuffle=shuffle,
                          generator=torch.Generator().manual_seed(args.seed),
                          collate_fn=partial(collate, pad=tokenizer.pad))

    model = HybridCNNBiLSTM(len(tokenizer.vocab)+2, variant, dim).to(device)
    counts = np.bincount(data.labels[train])
    weights = torch.tensor(len(train) / (2 * counts), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)

    def logits(tokens, lengths, numeric):
        x = tokens.to(device)
        if encoder is not None:
            mask = torch.arange(x.shape[1], device=device)[None, :] < lengths.to(device)[:, None]
            with torch.no_grad():
                x = encoder(input_ids=x, attention_mask=mask.long()).last_hidden_state
        return model(x, lengths, numeric.to(device))

    @torch.no_grad()
    def predict(ix):
        model.eval()
        scores = []
        for tokens, lengths, numeric, _ in loader(ix):
            scores.append(logits(tokens, lengths, numeric).softmax(-1)[:, 1].cpu().numpy())
        result = np.concatenate(scores)
        if not np.isfinite(result).all():
            raise ValueError("Non-finite model scores")
        return result

    batches = loader(train, shuffle=True)
    validation = parts["validation"]
    best_ap, best_epoch, history = -1, 0, []
    for epoch in range(1, args.epochs+1):
        model.train()
        loss_sum = 0.
        for tokens, lengths, numeric, y in batches:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(logits(tokens, lengths, numeric), y.to(device))
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            loss_sum += loss.item()
        ap = float(average_precision_score(data.labels[validation], predict(validation)))
        history.append({"train_loss": loss_sum/len(batches), "validation_ap": ap})
        print(variant, epoch, history[-1], flush=True)
        if ap > best_ap:
            best_ap, best_epoch, best_state = ap, epoch, deepcopy(model.state_dict())
        elif epoch - best_epoch >= 3:
            break

    model.load_state_dict(best_state)
    val_scores = predict(validation)
    if not np.isclose(average_precision_score(data.labels[validation], val_scores), best_ap):
        raise RuntimeError("Restored checkpoint did not reproduce validation AP")
    threshold = select_threshold(data.labels[validation], val_scores)
    settings = {"variant": variant, "context_dim": dim,
                "encoder": args.parsbert.name if args.parsbert else "learned",
                "label_source": args.label_source}
    torch.save({**settings, "threshold": threshold, "state": best_state, "features": tokenizer.metadata()},
               args.output / f"{variant}.pt")
    info = {**settings, "best_epoch": best_epoch, "history": history,
            "max_epochs": args.epochs, "torch": str(torch.__version__), "batch_size": args.batch_size,
            "class_weights": weights.tolist(), "device": args.device,
            "parameters": sum(p.numel() for p in model.parameters())}
    return threshold, predict(parts["test"]), info
