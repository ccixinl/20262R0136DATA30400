"""Error analysis on the validation split (CPU only, ~1 min).

Reads the final validation ranking of the re-ranker (outputs/<final>/final_val.npz,
rows in the order of the validation positions) and the first-stage encoder candidates,
and prints:

1. where the gold product ends up (rank buckets, incl. outside the top-50);
2. R@10 per category (top level and second level);
3. what the wrong top-1 is when the gold is missed: same store as the gold,
   near-duplicate title (word Jaccard), or a labeled (train) product;
4. R@10 by text properties (product description present, product length,
   review length, mean rating);
5. a few examples (first review, gold title, wrong top-1 title) for the case study.

Everything is also saved to outputs/analysis/analysis.json.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

from .common import SEED, Data, clean_text, doc_text, gold_rank, load_cands


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="project_release")
    p.add_argument("--out_dir", default="outputs")
    p.add_argument("--cand_dir", default="shared_msm", help="first-stage folder under out_dir (cands_labeled.npz)")
    p.add_argument("--final", default="rerank_hybrid_msm_l12_prep", help="folder with final_val.npz")
    p.add_argument("--n_examples", type=int, default=4)
    p.add_argument("--val_ratio", type=float, default=0.1)
    return p.parse_args(argv)


def words(t):
    return set(re.findall(r"[a-z0-9]+", clean_text(t).lower()))


def jaccard(a, b):
    return len(a & b) / max(len(a | b), 1)


def table(title, rows, header):
    print(f"\n{title}")
    print("  " + "  ".join(f"{h:>10}" if i else f"{h:<45}" for i, h in enumerate(header)))
    for r in rows:
        print("  " + "  ".join(f"{v:>10}" if i else f"{str(v)[:45]:<45}" for i, v in enumerate(r)))


def by_group(keys, hit10, hit1, min_n=20):
    out = []
    for k in sorted(set(keys), key=lambda k: -sum(1 for x in keys if x == k)):
        m = np.array([x == k for x in keys])
        if m.sum() >= min_n:
            out.append([k, int(m.sum()), round(float(hit1[m].mean()), 3), round(float(hit10[m].mean()), 3)])
    return out


def main(args):
    data = Data(args.data_dir, val_ratio=args.val_ratio)
    base = Path(args.out_dir)
    vp = data.pos("val")
    gold = data.gold("val")
    ranked, _ = load_cands(base / args.final / "final_val.npz")
    enc_idx, _ = load_cands(base / args.cand_dir / "cands_labeled.npz")
    rank = gold_rank(ranked, gold)                 # 0-based within the re-ranked top-50, -1 if absent
    drank = gold_rank(enc_idx[vp], gold)          # 0-based within the encoder top-200, -1 if absent
    hit1, hit10 = rank == 0, (rank >= 0) & (rank < 10)
    res = {"final": args.final, "n_val": int(len(vp)), "R@1": float(hit1.mean()), "R@10": float(hit10.mean())}
    print(f"validation: {len(vp)} instances, {args.final}: R@1 {hit1.mean():.4f}  R@10 {hit10.mean():.4f}")

    # 1. rank buckets
    buckets = [("rank 1", rank == 0), ("rank 2-3", (rank >= 1) & (rank < 3)), ("rank 4-10", (rank >= 3) & (rank < 10)),
               ("rank 11-20", (rank >= 10) & (rank < 20)), ("rank 21-50", rank >= 20),
               ("not in top-50, encoder rank 51-200", (rank < 0) & (drank >= 0)),
               ("not in encoder top-200", (rank < 0) & (drank < 0))]
    table("1. Where the gold product ends up", [[n, int(m.sum()), round(float(m.mean()), 3)] for n, m in buckets],
          ["bucket", "count", "share"])
    res["rank_buckets"] = {n: round(float(m.mean()), 4) for n, m in buckets}

    # 2. categories
    paths = [[p.strip() for p in data.labeled[i]["category_path"].split(">")] for i in vp]
    top = [p[0] for p in paths]
    second = [" > ".join(p[:2]) for p in paths]
    rows_top = by_group(top, hit10, hit1)
    rows_sec = by_group(second, hit10, hit1, min_n=30)
    table("2a. R@10 by top-level category", rows_top, ["category", "n", "R@1", "R@10"])
    table("2b. R@10 by second-level category (n >= 30)", rows_sec, ["category", "n", "R@1", "R@10"])
    res["category_top"], res["category_second"] = rows_top, rows_sec

    # 3. what the wrong top-1 is
    cat = data.catalog
    train_items = set(data.labeled_gold[data.train_pos].tolist())
    miss = np.nonzero(~hit10)[0]
    wrong1 = ranked[miss, 0]
    g_items = gold[miss]
    same_store = np.array([bool(clean_text(cat[g].get("store"))) and
                           clean_text(cat[g].get("store")).lower() == clean_text(cat[w].get("store")).lower()
                           for g, w in zip(g_items, wrong1)])
    jac = np.array([jaccard(words(cat[g].get("title")), words(cat[w].get("title"))) for g, w in zip(g_items, wrong1)])
    is_train = np.array([int(w) in train_items for w in wrong1])
    rows3 = [["same store as gold", round(float(same_store.mean()), 3)],
             ["title word overlap >= 0.5 (near duplicate)", round(float((jac >= 0.5).mean()), 3)],
             ["title word overlap 0.3-0.5", round(float(((jac >= 0.3) & (jac < 0.5)).mean()), 3)],
             ["title word overlap < 0.3", round(float((jac < 0.3).mean()), 3)],
             ["same store AND overlap >= 0.5", round(float((same_store & (jac >= 0.5)).mean()), 3)],
             ["wrong top-1 is a labeled (train) product", round(float(is_train.mean()), 3)]]
    table(f"3. Misses (gold not in top-10, n={len(miss)}): what the wrong top-1 is", rows3, ["type", "share"])
    res["misses"] = {r[0]: r[1] for r in rows3}

    # 4. text properties
    g_all = gold
    desc = np.array([bool(clean_text(cat[g].get("description"))) for g in g_all])
    dlen = np.array([len(doc_text(cat[g]).split()) for g in g_all])
    rlen = np.array([sum(len(clean_text(r.get("text")).split()) for r in data.labeled[i]["reviews"]) for i in vp])
    rate = np.array([np.mean([r.get("rating") or 0 for r in data.labeled[i]["reviews"]]) for i in vp])

    def split_rows(name, masks):
        return [[f"{name}: {n}", int(m.sum()), round(float(hit10[m].mean()), 3) if m.sum() else "-"] for n, m in masks]

    q = lambda a, p: np.percentile(a, p)
    rows4 = (split_rows("product description", [("present", desc), ("empty", ~desc)]) +
             split_rows("product words", [(f"< {q(dlen, 33):.0f}", dlen < q(dlen, 33)),
                                          ("middle", (dlen >= q(dlen, 33)) & (dlen < q(dlen, 67))),
                                          (f">= {q(dlen, 67):.0f}", dlen >= q(dlen, 67))]) +
             split_rows("review words (5 reviews)", [(f"< {q(rlen, 33):.0f}", rlen < q(rlen, 33)),
                                                     ("middle", (rlen >= q(rlen, 33)) & (rlen < q(rlen, 67))),
                                                     (f">= {q(rlen, 67):.0f}", rlen >= q(rlen, 67))]) +
             split_rows("mean rating", [("< 3", rate < 3), ("3 - 4.5", (rate >= 3) & (rate < 4.5)), (">= 4.5", rate >= 4.5)]))
    table("4. R@10 by text properties", rows4, ["group", "n", "R@10"])
    res["text_properties"] = rows4

    # 5. examples for the case study
    rng = np.random.RandomState(SEED)
    near = miss[(jac >= 0.5)]
    far = miss[(jac < 0.3)]
    examples = []
    for kind, pool in (("near duplicate", near), ("different product", far)):
        for j in rng.choice(pool, min(args.n_examples, len(pool)), replace=False) if len(pool) else []:
            i = vp[j]
            ex = {"kind": kind, "query_id": data.labeled[i]["query_id"], "gold_rank": int(rank[j]) + 1 if rank[j] >= 0 else None,
                  "review": " ".join(clean_text(data.labeled[i]["reviews"][0].get("text")).split()[:30]),
                  "gold": clean_text(cat[gold[j]].get("title"))[:120],
                  "top1": clean_text(cat[ranked[j, 0]].get("title"))[:120]}
            examples.append(ex)
            print(f"\n[{kind}] {ex['query_id']}  gold rank: {ex['gold_rank'] or '> 50'}\n"
                  f"  review : {ex['review']}\n  gold   : {ex['gold']}\n  top-1  : {ex['top1']}")
    res["examples"] = examples

    out = base / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / "analysis.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"\nSaved -> {out / 'analysis.json'}")


if __name__ == "__main__":
    main(parse_args())
