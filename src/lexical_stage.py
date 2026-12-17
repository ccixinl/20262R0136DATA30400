"""Stage 2b: lexical (TF-IDF) score added to the re-ranked top-50 (CPU, a few minutes).

Multi-stage pipeline: the bi-encoder and the cross-encoder never get an
explicit word-match score, although reviews often repeat rare words of the
product title (26.5% of validation queries share a title word that appears in
at most 20 catalog titles). Here every (query, candidate) pair of the
re-ranked top-50 gets the TF-IDF cosine between

    query   : the five reviews joined (full text)
    product : title x2 + store + features + description (full text, no truncation)

with sublinear tf on both sides, English stop words, and IDF from the catalog
and all reviews (labeled + test, no labels used). A local check gave TF-IDF
retrieval alone validation R@10 0.505 over the 50,000 products.

    score = fused + mu * z(tfidf)

fused = z(cross-encoder) + w * z(cosine) from rerank_stage.py, kept on its own
scale so that the review-evidence weight (lambda = 1, tuned on Kaggle) keeps its
meaning. mu is chosen on validation; the gain is also measured with 2-fold
cross-fitting (mu chosen on one half, R@10 measured on the other) with a paired
bootstrap interval, and the verdict is printed.

Output: outputs/rerank_<rerank>_lex/final_{val,test}.npz, the input of
review_stage.py (--base rerank_<rerank>_lex). No submission file is written here.
Result (msm, 2026-12-07): mu = 0.3, val R@10 0.6905 -> 0.6975, cross-fitted gain
+0.6%p (95% interval -0.2 .. +1.45): below the 1%p bar, so not used. The same
TF-IDF is used before the cross-encoder in hybrid_stage.py instead.
"""
import argparse
import time
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .common import SEED, Data, doc_text, load_cands, query_text, recall_at, save_cands, update_results


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="project_release")
    p.add_argument("--out_dir", default="outputs")
    p.add_argument("--rerank", default="hybrid_msm_l12_prep", help="outputs/rerank_<rerank>/final_{val,test}.npz")
    p.add_argument("--mus", default="0,0.1,0.2,0.3,0.5,0.75,1,1.5,2,3", help="weights of z(tfidf) to try")
    p.add_argument("--title_repeat", type=int, default=2)
    p.add_argument("--min_df", type=int, default=2)
    p.add_argument("--chunk", type=int, default=1000, help="queries per block")
    p.add_argument("--val_ratio", type=float, default=0.1)
    return p.parse_args(argv)


def tfidf_matrices(data, title_repeat=2, min_df=2):
    """L2-normalized TF-IDF rows (float32 CSR) of the catalog, the labeled queries and the test queries."""
    docs = [doc_text(c, title_repeat=title_repeat) for c in data.catalog]
    lab_q = [query_text(q) for q in data.labeled]
    test_q = [query_text(q) for q in data.test]
    vec = TfidfVectorizer(sublinear_tf=True, min_df=min_df, stop_words="english", dtype=np.float32)
    vec.fit(docs + lab_q + test_q)
    return vec.transform(docs).tocsr(), vec.transform(lab_q).tocsr(), vec.transform(test_q).tocsr()


def cross_fitted_gain(hit, mus):
    """2-fold cross-fitting of a weight: chosen on one half of validation, measured on the other, vs mu = 0.

    hit: {mu: boolean array over the validation instances}. Returns (gain, low, high), the last two a
    95% paired bootstrap interval.
    """
    n = len(hit[0.0])
    perm = np.random.RandomState(SEED).permutation(n)
    halves = (perm[:n // 2], perm[n // 2:])
    cross = np.zeros(n, dtype=bool)
    for a, b in (halves, halves[::-1]):
        m_a = max(mus, key=lambda m: (hit[m][a].mean(), -m))
        cross[b] = hit[m_a][b]
    diff = cross.astype(float) - hit[0.0]
    boot = [diff[np.random.RandomState(i).randint(0, n, n)].mean() for i in range(2000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)


def zscore_rows(x, valid):
    """Standardize each row over its valid entries; invalid entries -> 0 (no effect when added)."""
    xm = np.where(valid, x, np.nan)
    z = (x - np.nanmean(xm, 1, keepdims=True)) / (np.nanstd(xm, 1, keepdims=True) + 1e-6)
    return np.where(valid, z, 0.0)


def pair_cosine(Q, D, idx, chunk):
    """TF-IDF cosine between query row i and each candidate idx[i, t] (rows of Q and D are L2-normalized)."""
    out = np.zeros(idx.shape, dtype=np.float32)
    for s in range(0, len(idx), chunk):
        block = idx[s:s + chunk]
        rows = np.repeat(np.arange(s, s + len(block)), block.shape[1])
        cols = np.maximum(block.ravel(), 0)
        out[s:s + chunk] = np.asarray(Q[rows].multiply(D[cols]).sum(1)).reshape(block.shape)
    return out


def order(idx, score):
    o = np.argsort(-score, axis=1, kind="stable")
    return np.take_along_axis(idx, o, 1), np.take_along_axis(score, o, 1)


def hits10(idx, score, gold):
    return (order(idx, score)[0][:, :10] == gold[:, None]).any(1)


def main(args):
    t0 = time.time()
    base = Path(args.out_dir)
    out = base / f"rerank_{args.rerank}_lex"
    data = Data(args.data_dir, val_ratio=args.val_ratio)

    D, QL, QT = tfidf_matrices(data, args.title_repeat, args.min_df)
    print(f"TF-IDF vocabulary {D.shape[1]} ({time.time() - t0:.0f}s)")

    # Lexical retrieval alone over the whole catalog (report baseline).
    vp, gold = data.pos("val"), data.gold("val")
    top = np.zeros((len(vp), 100), dtype=np.int64)
    for s in range(0, len(vp), args.chunk):
        S = (QL[vp[s:s + args.chunk]] @ D.T).toarray()
        part = np.argpartition(-S, 100, 1)[:, :100]
        top[s:s + args.chunk] = np.take_along_axis(part, np.argsort(-np.take_along_axis(S, part, 1), 1), 1)
    update_results(args.out_dir, "Lexical TF-IDF retrieval alone (val)", recall_at(top, gold, ks=(1, 10, 50, 100)))

    # Validation: re-ranked top-50 + mu * z(tfidf).
    v_idx, v_sc = load_cands(base / f"rerank_{args.rerank}" / "final_val.npz")  # rows follow data.pos("val")
    v_valid = v_idx >= 0
    v_lex = zscore_rows(pair_cosine(QL[vp], D, v_idx, args.chunk), v_valid)
    mus = sorted({0.0, *(float(m) for m in args.mus.split(","))})
    hit = {m: hits10(v_idx, v_sc + m * v_lex, gold) for m in mus}
    for m in mus:
        print(f"  mu={m:<5g} val R@10 = {hit[m].mean():.4f}")
    mu = max(mus, key=lambda m: (hit[m].mean(), -m))  # ties -> smaller mu

    gain, lo, hi = cross_fitted_gain(hit, mus)  # mu chosen on one half, measured on the other
    print(f"chosen mu={mu}: val R@10 {hit[0.0].mean():.4f} -> {hit[mu].mean():.4f}; "
          f"cross-fitted gain {gain:+.4f} (95% interval {lo:+.4f} .. {hi:+.4f})")
    print("verdict:", "worth a Kaggle submission (>= +1%p)" if gain >= 0.01
          else "below +1%p on validation (Kaggle may still differ; previous best stays the reference)")
    update_results(args.out_dir, f"Re-rank + TF-IDF (mu={mu}, rerank_{args.rerank})",
                   {"R@10": round(float(hit[mu].mean()), 4), "R@10 without": round(float(hit[0.0].mean()), 4),
                    "cross-fitted gain": round(float(gain), 4)})
    save_cands(out / "final_val.npz", *order(v_idx, v_sc + mu * v_lex))

    # Test: same mu.
    t_idx, t_sc = load_cands(base / f"rerank_{args.rerank}" / "final_test.npz")
    t_lex = zscore_rows(pair_cosine(QT, D, t_idx, args.chunk), t_idx >= 0)
    save_cands(out / "final_test.npz", *order(t_idx, t_sc + mu * t_lex))
    print(f"-> {out}/final_{{val,test}}.npz (next: review_stage --base rerank_{args.rerank}_lex)")
    print(f"Done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main(parse_args())
