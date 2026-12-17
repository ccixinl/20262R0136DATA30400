"""Stage 1b: hybrid first stage = shared-encoder cosine + TF-IDF over the whole catalog (CPU, ~5 min).

The cross-encoder only re-ranks what the first stage gives it, and with the shared encoder alone 16%
of the validation golds are outside the top-50 (msm: R@50 0.84). TF-IDF alone reaches val R@10 0.525
(BM25 0.3375) and makes different mistakes, but added after the cross-encoder it gained only +0.6%p
(lexical_stage, section 2b), because the cross-encoder already reads the words. Here it joins before
the cross-encoder, where it can bring missed golds into the top-50:

    hybrid(q, p) = z(cos(q, p)) + mu * z(tfidf(q, p))

z = standardization of one query's scores over all 50,000 products. The cosine comes from the
embeddings saved by shared_stage (product_emb.npy, review_emb_{labeled,test}.npy): no GPU and no
re-encoding. TF-IDF as in lexical_stage (five reviews joined vs title x2 + store + features +
description, sublinear tf, English stop words, IDF from the catalog and all reviews).

mu is chosen on validation by R@50 (the ceiling of the cross-encoder). R@1/10/50/100/200 are printed
for every mu (mu = 0 is the encoder alone) and for TF-IDF alone, with the cross-fitted R@50 gain and
its 95% interval. A gain of at least +3%p R@50 is worth retraining the cross-encoder on these
candidates (rerank_stage --cand_dir hybrid_<tag>).

Result (msm, 2026-12-07): mu = 0.15, val R@10 0.589 -> 0.675, R@50 0.839 -> 0.885 (cross-fitted R@50
gain +4.4%p); Kaggle 0.6174 -> 0.6920 for the first stage alone. With the cross-encoder trained on these
candidates: re-ranked 0.7149 -> 0.7376 and final 0.7498 -> 0.7630.
Round 2 (encoder retrained from round 1 with these candidates as hard negatives, then this stage again on
its embeddings, hybrid_msm_r2): val R@50 0.885 -> 0.8955; re-ranked 0.7376 -> 0.7471, final 0.7630 -> 0.7707.

Outputs (outputs/hybrid_<tag>/): cands_{labeled,test}.npz (top-200 by hybrid score, same layout as
shared_stage), final_{val,test}.npz (top-50) and submissions/hybrid_<tag>.csv.
"""
import argparse
import time
from pathlib import Path

import numpy as np

from .common import Data, recall_at, save_cands, update_results, write_submission
from .lexical_stage import cross_fitted_gain, tfidf_matrices

KS = (1, 10, 50, 100, 200)
WORTH = 0.03  # cross-fitted R@50 gain that justifies retraining the cross-encoder


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="project_release")
    p.add_argument("--out_dir", default="outputs")
    p.add_argument("--cand_dir", default="shared_msm",
                   help="shared_stage folder under out_dir with product_emb.npy and review_emb_{labeled,test}.npy")
    p.add_argument("--tag", default="", help="output folder outputs/hybrid_<tag> (default: cand_dir without shared_)")
    p.add_argument("--mus", default="0,0.02,0.05,0.1,0.15,0.2,0.3,0.5,0.75,1,1.5,2",
                   help="weights of z(tfidf) to try")
    p.add_argument("--mu", type=float, default=None, help="use this weight instead of choosing it on validation")
    p.add_argument("--topk", type=int, default=200, help="candidates saved per query")
    p.add_argument("--n_final", type=int, default=50, help="candidates in final_{val,test}.npz")
    p.add_argument("--chunk", type=int, default=500, help="queries per block (block x 50,000 scores in memory)")
    p.add_argument("--title_repeat", type=int, default=2)
    p.add_argument("--min_df", type=int, default=2)
    p.add_argument("--val_ratio", type=float, default=0.1)
    return p.parse_args(argv)


def zrows(s):
    """Standardize each row (one query's scores over the whole catalog), in place."""
    s -= s.mean(1, keepdims=True)
    s /= s.std(1, keepdims=True) + 1e-6
    return s


def blocks(q_emb, p_emb, q_tfidf, d_tfidf, rows, chunk):
    """Yield (start, z(cosine), z(tfidf)) for the query rows `rows`, `chunk` queries at a time."""
    for s in range(0, len(rows), chunk):
        r = rows[s:s + chunk]
        yield s, zrows(q_emb[r] @ p_emb.T), zrows((q_tfidf[r] @ d_tfidf.T).toarray())


def gold_ranks(zc, zt, gold, mus):
    """0-based rank of the gold product under each mu, and under TF-IDF alone (ties count in its favor)."""
    rows = np.arange(len(gold))
    out = {}
    for m in mus:
        h = zc + m * zt
        out[m] = (h > h[rows, gold][:, None]).sum(1)
    out["tfidf"] = (zt > zt[rows, gold][:, None]).sum(1)
    return out


def top_k(h, k):
    part = np.argpartition(-h, k - 1, axis=1)[:, :k]
    ps = np.take_along_axis(h, part, 1)
    o = np.argsort(-ps, axis=1, kind="stable")
    return np.take_along_axis(part, o, 1), np.take_along_axis(ps, o, 1)


def row(name, rank):
    return f"  {name:<22}" + "".join(f"{(rank < k).mean():>8.4f}" for k in KS)


def main(args):
    t0 = time.time()
    base = Path(args.out_dir)
    src = base / args.cand_dir
    out = base / f"hybrid_{args.tag or args.cand_dir.removeprefix('shared_')}"
    data = Data(args.data_dir, val_ratio=args.val_ratio)

    p_emb = np.load(src / "product_emb.npy").astype(np.float32)
    q_emb = {s: np.load(src / f"review_emb_{s}.npy").astype(np.float32) for s in ("labeled", "test")}
    for name, a, n in (("product_emb", p_emb, len(data.catalog)), ("review_emb_labeled", q_emb["labeled"],
                       len(data.labeled)), ("review_emb_test", q_emb["test"], len(data.test))):
        if len(a) != n:
            raise ValueError(f"{src}/{name}.npy has {len(a)} rows, expected {n}: rerun shared_stage on this data")
    d_tfidf, lab_tfidf, test_tfidf = tfidf_matrices(data, args.title_repeat, args.min_df)
    q_tfidf = {"labeled": lab_tfidf, "test": test_tfidf}
    print(f"{args.cand_dir} embeddings + TF-IDF vocabulary {d_tfidf.shape[1]} ({time.time() - t0:.0f}s)")

    # ---- validation: R@k for every mu
    vp, gold = data.pos("val"), data.gold("val")
    mus = sorted({0.0, *(float(m) for m in args.mus.split(","))} if args.mu is None else {0.0, args.mu})
    ranks = {m: np.empty(len(vp), dtype=np.int64) for m in [*mus, "tfidf"]}
    for s, zc, zt in blocks(q_emb["labeled"], p_emb, q_tfidf["labeled"], d_tfidf, vp, args.chunk):
        for m, r in gold_ranks(zc, zt, gold[s:s + len(zc)], mus).items():
            ranks[m][s:s + len(zc)] = r
    print(f"validation ({len(vp)} instances)".ljust(24) + "".join(f"{f'R@{k}':>8}" for k in KS))
    print(row("TF-IDF alone", ranks["tfidf"]))
    for m in mus:
        print(row(f"mu={m:g}" + (" (encoder alone)" if m == 0 else ""), ranks[m]))
    if args.mu is None:
        mu = max(mus, key=lambda m: ((ranks[m] < 50).mean(), (ranks[m] < 10).mean(), -m))
        if mu == mus[-1] and len(mus) > 2:
            print(f"note: mu={mu:g} is the largest value tried; larger values (--mus) may do better")
    else:
        mu = args.mu
    gain, lo, hi = cross_fitted_gain({m: ranks[m] < 50 for m in mus}, mus)
    r50, r10 = (ranks[mu] < 50).mean(), (ranks[mu] < 10).mean()
    print(f"chosen mu={mu:g}: val R@50 {(ranks[0.0] < 50).mean():.4f} -> {r50:.4f}, "
          f"R@10 {(ranks[0.0] < 10).mean():.4f} -> {r10:.4f}; "
          f"cross-fitted R@50 gain {gain:+.4f} (95% interval {lo:+.4f} .. {hi:+.4f})")
    print("verdict:", f"worth retraining the cross-encoder on {out.name} (R@50 gain >= +{WORTH:.0%}p)" if gain >= WORTH
          else f"R@50 gain below +{WORTH:.0%}p: keep the {args.cand_dir} candidates")

    # ---- every query with the chosen mu -> candidate files in the shared_stage layout
    k = min(args.topk, len(p_emb))
    for split in ("labeled", "test"):
        n = len(q_emb[split])
        idx, sc = np.empty((n, k), dtype=np.int64), np.empty((n, k), dtype=np.float32)
        for s, zc, zt in blocks(q_emb[split], p_emb, q_tfidf[split], d_tfidf, np.arange(n), args.chunk):
            idx[s:s + len(zc)], sc[s:s + len(zc)] = top_k(zc + mu * zt, k)
        save_cands(out / f"cands_{split}.npz", idx, sc)
        n_final = min(args.n_final, k)
        if split == "labeled":
            save_cands(out / "final_val.npz", idx[vp, :n_final], sc[vp, :n_final])
            update_results(args.out_dir, f"Hybrid first stage (mu={mu:g}, {out.name})",
                           {**recall_at(idx[vp], gold, ks=KS), "R@50 gain (cross-fitted)": round(gain, 4)})
        else:
            save_cands(out / "final_test.npz", idx[:, :n_final], sc[:, :n_final])
            write_submission(base / "submissions" / f"{out.name}.csv", data.query_ids("test"), idx[:, :10],
                             data.item_ids)
    print(f"-> {out}/cands_{{labeled,test}}.npz (next, if adopted: rerank_stage --cand_dir {out.name})")
    print(f"Done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main(parse_args())
