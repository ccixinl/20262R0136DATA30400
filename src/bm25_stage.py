"""Stage 1: BM25 sparse retrieval over the product catalog (CPU).

Query = the five reviews concatenated; document = title (x2) + store +
features + description. Saves top-K candidates for all labeled and test
instances, reports validation recall, and writes a BM25 submission.
"""
import argparse
import os
import time
from pathlib import Path

import bm25s
import numpy as np
import Stemmer

from .common import (Data, doc_text, query_text, recall_at, save_cands, set_seed,
                     split_cands, update_results, write_submission)


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="project_release")
    p.add_argument("--out_dir", default="outputs")
    p.add_argument("--topk", type=int, default=300)
    p.add_argument("--k1", type=float, default=1.2)
    p.add_argument("--b", type=float, default=0.75)
    p.add_argument("--title_repeat", type=int, default=2)
    p.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--student_id", default="studentID")
    return p.parse_args(argv)


def tokenize_queries(texts, stemmer, vocab):
    toks = bm25s.tokenize(texts, stopwords="en", stemmer=stemmer, return_ids=False, show_progress=False)
    fallback = next(iter(vocab))
    # Drop words unseen in the catalog; keep at least one token per query.
    return [[t for t in q if t in vocab] or [fallback] for q in toks]


def main(args):
    set_seed()
    t0 = time.time()
    out = Path(args.out_dir) / "bm25"
    data = Data(args.data_dir, val_ratio=args.val_ratio)
    stemmer = Stemmer.Stemmer("english")

    corpus = [doc_text(c, title_repeat=args.title_repeat) for c in data.catalog]
    corpus_tok = bm25s.tokenize(corpus, stopwords="en", stemmer=stemmer, show_progress=False)
    retriever = bm25s.BM25(k1=args.k1, b=args.b)
    retriever.index(corpus_tok)
    vocab = retriever.vocab_dict
    print(f"Indexed {len(corpus)} products, vocab {len(vocab)} ({time.time() - t0:.0f}s)")

    results = {}
    for split in ("labeled", "test"):
        texts = [query_text(q) for q in data.queries(split)]
        q_tok = tokenize_queries(texts, stemmer, vocab)
        idx, scores = retriever.retrieve(q_tok, k=args.topk, n_threads=args.threads, show_progress=True)
        save_cands(out / f"cands_{split}.npz", np.asarray(idx), np.asarray(scores))
        results[split] = np.asarray(idx)
        print(f"Retrieved {split}: {len(texts)} queries ({time.time() - t0:.0f}s)")

    val_idx = split_cands(data, results["labeled"], "val")
    update_results(args.out_dir, "BM25", recall_at(val_idx, data.gold("val")))
    write_submission(Path(args.out_dir) / "submissions" / "bm25.csv",
                     data.query_ids("test"), results["test"][:, :10], data.item_ids)


if __name__ == "__main__":
    main(parse_args())
