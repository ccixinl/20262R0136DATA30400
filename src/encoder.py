"""Shared encoder pieces: the bi-encoder (mean pooling + L2), batch encoding, search and hard negatives.

Used by shared_stage (training), review_stage (review channel) and visualize (matching graphs).
Reviews get the "query: " prefix, products the "passage: " prefix.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm.auto import tqdm
from transformers import AutoModel

from .common import doc_text, load_cands, review_texts


class BiEncoder(nn.Module):
    """Mean pooling + L2 normalization over a Hugging Face encoder."""

    def __init__(self, name):
        super().__init__()
        self.model = AutoModel.from_pretrained(name)
        self.dim = self.model.config.hidden_size

    def forward(self, enc):
        h = self.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
        emb = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
        return F.normalize(emb.float(), dim=-1)

    def save(self, path, tokenizer):
        Path(path).mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        tokenizer.save_pretrained(path)


def mean_by_owner(emb, owner, n):
    """Average review embeddings that belong to the same query, then normalize."""
    out = torch.zeros(n, emb.size(1), device=emb.device, dtype=emb.dtype).index_add_(0, owner, emb)
    cnt = torch.bincount(owner, minlength=n).clamp(min=1).unsqueeze(1).to(emb.dtype)
    return F.normalize(out / cnt, dim=-1)


def flatten_reviews(queries):
    texts, owner = [], []
    for i, q in enumerate(queries):
        for t in review_texts(q):
            texts.append("query: " + t)
            owner.append(i)
    return texts, owner


@torch.no_grad()
def encode(model, tok, texts, max_len, bs, device, desc="encode"):
    model.eval()
    order = np.argsort([-len(t) for t in texts], kind="stable")  # similar lengths per batch
    out = np.empty((len(texts), model.dim), dtype=np.float32)
    for s in tqdm(range(0, len(texts), bs), desc=desc, leave=False):
        ids = order[s:s + bs]
        enc = tok([texts[i] for i in ids], padding=True, truncation=True,
                  max_length=max_len, return_tensors="pt").to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            e = model(enc)
        out[ids] = e.float().cpu().numpy()
    return out


@torch.no_grad()
def search(q_emb, d_emb, topk, device, chunk=2048):
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    D = torch.from_numpy(d_emb).to(device, dtype)
    idx_all, sc_all = [], []
    for s in range(0, len(q_emb), chunk):
        Q = torch.from_numpy(q_emb[s:s + chunk]).to(device, dtype)
        v, i = (Q @ D.T).float().topk(topk, dim=1)
        idx_all.append(i.cpu().numpy())
        sc_all.append(v.cpu().numpy())
    return np.concatenate(idx_all), np.concatenate(sc_all)


def encode_products(model, tok, data, args, device):
    texts = ["passage: " + doc_text(c) for c in data.catalog]
    return encode(model, tok, texts, args.d_max_len, args.encode_bs, device, "products")


def hard_negative_pool(model, tok, data, args, device):
    """Top-k candidates of each training instance minus its gold.

    args.hard_neg_from: a folder under out_dir with cands_labeled.npz (bm25 = BM25 top-k; hybrid_<tag> = the
    hybrid top-k of an earlier encoder, for a second training round), or "zeroshot" (the untrained encoder).
    """
    pos = data.train_pos
    gold = data.labeled_gold[pos]
    if args.hard_neg_from != "zeroshot":
        path = Path(args.out_dir) / args.hard_neg_from / "cands_labeled.npz"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: run the stage that writes it first "
                                    f"(src.bm25_stage for bm25, src.hybrid_stage for hybrid_<tag>)")
        idx = load_cands(path)[0][pos, :args.hard_neg_topk]
    else:
        d_emb = encode_products(model, tok, data, args, device)
        texts, owner = flatten_reviews([data.labeled[p] for p in pos])
        e = torch.from_numpy(encode(model, tok, texts, args.q_max_len, args.encode_bs * 2, device, "train reviews"))
        q_emb = mean_by_owner(e, torch.tensor(owner), len(pos)).numpy()
        idx, _ = search(q_emb, d_emb, args.hard_neg_topk, device)
    return [[int(j) for j in row if j != g] for row, g in zip(idx, gold)]
