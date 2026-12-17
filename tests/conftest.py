"""Tiny fake data + tiny random BERT models so the stages can run end-to-end on CPU in seconds."""
import json
import os
import random

import pytest

os.environ.setdefault("MPLBACKEND", "Agg")  # no GUI backend in tests (the local Tk install is broken)

WORDS = [f"w{i}" for i in range(60)] + ["query", "passage", "store", "title", "great", "product", "color"]


def _text(rng, n):
    return " ".join(rng.choice(WORDS) for _ in range(n))


def _review(rng, n=8):
    return {"text": _text(rng, n), "rating": 5.0, "helpful_vote": 0, "verified_purchase": True,
            "timestamp": 1600000000000}


def make_data(root, n_items=40, n_labeled=30, n_test=10, seed=0):
    rng = random.Random(seed)
    catalog = []
    for i in range(n_items):
        catalog.append({"item_id": f"I{i:05d}", "title": f"title w{i} " + _text(rng, 3),
                        "store": "" if i == 0 else f"store{i % 3}",
                        "features": _text(rng, 12), "description": "" if i % 2 else _text(rng, 6)})
    labeled = [{"query_id": f"TR{i:05d}", "item_id": f"I{i:05d}", "category_path": "A > B > C",
                "reviews": [_review(rng) for _ in range(5)]} for i in range(n_labeled)]
    test = [{"query_id": f"TE{i:05d}", "reviews": [_review(rng) for _ in range(1 if i == 0 else 5)]}
            for i in range(n_test)]
    root.mkdir(parents=True, exist_ok=True)
    for name, obj in (("catalog.json", catalog), ("train_gold.json", labeled), ("test_queries.json", test)):
        with open(root / name, "w", encoding="utf-8") as f:
            json.dump(obj, f)
    (root / "category_taxonomy.txt").write_text("A > B > C\n", encoding="utf-8")
    return root


def _tokenizer(path):
    from transformers import BertTokenizer
    path.mkdir(parents=True, exist_ok=True)
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", ":", "."] + WORDS
    (path / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
    return BertTokenizer(str(path / "vocab.txt")), len(vocab)


def _config(n_vocab):
    from transformers import BertConfig
    return BertConfig(vocab_size=n_vocab, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                      intermediate_size=64, max_position_embeddings=512)


@pytest.fixture(scope="session")
def tiny_env(tmp_path_factory):
    import torch
    from transformers import BertForSequenceClassification, BertModel
    torch.manual_seed(0)
    root = tmp_path_factory.mktemp("env")
    data_dir = make_data(root / "data")
    tok, n_vocab = _tokenizer(root / "tiny")
    BertModel(_config(n_vocab)).save_pretrained(root / "tiny")
    tok.save_pretrained(root / "tiny")
    ce_cfg = _config(n_vocab)
    ce_cfg.num_labels = 1
    ce_tok, _ = _tokenizer(root / "tiny_ce")
    BertForSequenceClassification(ce_cfg).save_pretrained(root / "tiny_ce")
    ce_tok.save_pretrained(root / "tiny_ce")
    from src import bm25_stage  # first stage of the pipeline: BM25 candidates = hard negatives of the encoders
    bm25_stage.main(bm25_stage.parse_args(["--data_dir", str(data_dir), "--out_dir", str(root / "outputs"),
                                           "--topk", "20", "--threads", "1"]))
    return {"data": data_dir, "encoder": root / "tiny", "ce": root / "tiny_ce", "root": root}
