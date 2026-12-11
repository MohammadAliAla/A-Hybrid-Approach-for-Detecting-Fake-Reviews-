"""Run with python -m unittest -v. Neural checks require the optional PyTorch install."""
import csv
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from model_training_pipeline import load_reviews, metrics, partition, select_threshold
from train_production_model import main, VARIANTS
from ultimate_feature_pipeline import TokenFeatures


class ReviewTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "reviews.csv"
        self.out = self.path.parent / "experiment"
        self.rows = [(i, f"نظر {i} نمونه {word}", j)
                     for i in range(24) for j, word in enumerate(["عالی", "ضعیف"])]
        self.write(self.rows)

    def write(self, rows):
        with self.path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["product_id", "cleaned_comment", "is_fake"])
            writer.writerows(rows)

    def test_duplicates_and_groups(self):
        self.write(self.rows + [self.rows[0]])
        data = load_reviews(self.path, "rules")
        self.assertEqual(data.duplicates, 1)
        parts = partition(data, 42)
        self.assertEqual(sorted(np.concatenate(list(parts.values()))), list(range(48)))
        for a in parts:
            for b in parts:
                if a != b:
                    self.assertTrue(set(data.products[parts[a]]).isdisjoint(data.products[parts[b]]))

    def test_missing_or_conflicting_evidence_fails(self):
        with self.assertRaises(ValueError):
            load_reviews(self.path, "independent")
        with self.assertRaises(FileNotFoundError):
            load_reviews(self.out, "rules")
        self.write(self.rows + [(1, self.rows[0][1], 1)])
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            load_reviews(self.path, "rules")
        self.write(self.rows[::2])
        with self.assertRaisesRegex(ValueError, "both labels"):
            partition(load_reviews(self.path, "rules"), 42)

    def test_train_only_vocabulary_and_no_mock(self):
        features = TokenFeatures(["یک متن فارسی"])
        ids, _ = features.transform(["جدید متن"])
        self.assertEqual(ids[0][0], 1)
        self.assertNotIn("جدید", features.vocab)
        with self.assertRaises(FileNotFoundError):
            TokenFeatures(["یک متن فارسی"], self.out)

    def test_positive_metrics(self):
        labels = np.array([0, 0, 1, 1])
        scores = np.array([.1, .2, .3, .4])
        self.assertAlmostEqual(select_threshold(labels, scores), .3)
        result = metrics(labels, scores, .5)
        self.assertIsNone(result["precision"])
        self.assertEqual(result["positive_f1"], 0.)
        self.assertEqual(result["roc_auc"], 1.)

    def experiment(self, *extra):
        argv = ["train", "--csv", str(self.path), "--output", str(self.out), *extra]
        with patch("sys.argv", argv):
            main()
        return json.loads((self.out / "report.json").read_text(encoding="utf-8"))

    def test_baseline(self):
        report = self.experiment()
        self.assertEqual(report["label_source"], "rules")
        self.assertEqual(set(report["models"]), {"tfidf", "majority"})
        self.assertTrue((self.out / "summary.html").exists())
        with self.assertRaises(FileExistsError):
            self.experiment()

    def test_adjudication_requires_its_own_labels(self):
        self.path.write_text(
            "product_id,cleaned_comment,is_fake,adjudicated_label,evidence_id\n"
            "one,متن فارسی,1,0,case-one\n", encoding="utf-8")
        self.assertEqual(load_reviews(self.path, "independent").labels.tolist(), [0])

    @unittest.skipUnless(importlib.util.find_spec("transformers") and
                         importlib.util.find_spec("torch"), "install optional encoder dependencies")
    def test_local_encoder_interface(self):
        # Tiny random test fixture for the local file interface only.
        from transformers import BertConfig, BertModel, BertTokenizerFast
        encoder = self.path.parent / "encoder"
        encoder.mkdir()
        vocab = encoder / "vocab.txt"
        vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nنظر\nعالی\nضعیف\n", encoding="utf-8")
        BertTokenizerFast(vocab_file=str(vocab)).save_pretrained(encoder)
        BertModel(BertConfig(vocab_size=8, hidden_size=16, num_hidden_layers=1,
                             num_attention_heads=2, intermediate_size=24)).save_pretrained(encoder)
        report = self.experiment("--neural", "hybrid", "--epochs", "1", "--parsbert", str(encoder))
        self.assertEqual(report["models"]["hybrid"]["context_dim"], 16)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "install torch")
    def test_neural_runs(self):
        import torch
        from hybrid_cnn_bilstm_model import HybridCNNBiLSTM
        torch.set_num_threads(1)
        report = self.experiment("--neural", *VARIANTS, "--epochs", "2")
        for name in VARIANTS:
            saved = torch.load(self.out / f"{name}.pt", weights_only=True, map_location="cpu")
            model = HybridCNNBiLSTM(len(saved["features"]["vocab"])+2, name)
            model.load_state_dict(saved["state"])
            model.eval()
            self.assertGreaterEqual(report["models"][name]["best_epoch"], 1)
            x = torch.tensor([[2, 3, 4]])
            args = (torch.tensor([3]), torch.ones(1, 4))
            with torch.no_grad():
                y = model(x, *args)
                torch.testing.assert_close(y, model(x, *args), rtol=0, atol=0)
                padded, weights = model(torch.tensor([[2, 3, 4, 0, 0]]), *args,
                                        return_attention=True)
                torch.testing.assert_close(padded, y)
                if name != "no-attention":
                    self.assertEqual(weights[:, :, 3:].count_nonzero().item(), 0)
                    self.assertEqual(weights[:, 3:, :].count_nonzero().item(), 0)


if __name__ == "__main__":
    unittest.main()
