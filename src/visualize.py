"""Final stage: comparison charts and review-to-product matching graphs.

1. Recall@k curves of every stage on the validation split.
2. Validation Recall@10 bar chart (from outputs/results.json).
3. Matching graphs for a success case and a failure case: the five reviews
   (left) linked to the final top-10 products (right). Edge width = cosine
   similarity between that single review and the product (shared encoder of
   --cand_dir). The gold product is green (red if it missed top-10).
"""
import argparse
import json
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoTokenizer

from .common import (Data, doc_text, get_device, gold_rank, load_cands, review_texts, set_seed,
                     split_cands)
from .encoder import BiEncoder
from .plotting import show_fig

GOLD = "#2e7d32"
MISS = "#c62828"
GREY = "#90a4ae"


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="project_release")
    p.add_argument("--out_dir", default="outputs")
    p.add_argument("--cand_dir", default="shared_msm",
                   help="first-stage folder under out_dir: its encoder/ and cands_labeled.npz")
    p.add_argument("--final", default="rerank_hybrid_msm_l12_prep", help="folder whose final_val.npz is the final ranking")
    p.add_argument("--baselines", default="bm25,shared_msm_zs",
                   help="other folders under out_dir with cands_labeled.npz to add to the recall curves")
    p.add_argument("--n_examples", type=int, default=1, help="success and failure cases to draw")
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--full_train", action="store_true")
    return p.parse_args(argv)


def first_stage(args):
    """Folder of the first-stage encoder and candidates: shared_<tag>."""
    return Path(args.out_dir) / args.cand_dir


def encoder_name(args):
    return f"Encoder ({first_stage(args).name})"


def collect_rankings(data, args):
    out = Path(args.out_dir)
    sources = {name: out / name / "cands_labeled.npz" for name in args.baselines.split(",") if name}
    sources[encoder_name(args)] = first_stage(args) / "cands_labeled.npz"
    ranks = {}
    for name, path in sources.items():
        if path.exists():
            ranks[name] = split_cands(data, load_cands(path)[0], "val")
    final = out / args.final / "final_val.npz"
    if final.exists():
        ranks[f"Re-ranked ({args.final})"] = load_cands(final)[0]
    return ranks


def plot_recall_curves(ranks, gold, path):
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, r in ranks.items():
        ks = np.arange(1, min(100, r.shape[1]) + 1)
        hit = r == gold[:, None]
        cum = np.cumsum(hit, axis=1).clip(max=1).mean(0)[:len(ks)]
        ax.plot(ks, cum, lw=2, label=f"{name} (R@10={cum[9]:.3f})")
    ax.axvline(10, color="k", ls="--", lw=1, alpha=0.6)
    ax.text(10.5, 0.02, "k = 10 (metric)", fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("k (log scale)")
    ax.set_ylabel("Recall@k (validation)")
    ax.set_title("Recall@k by stage")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8, loc="lower right")
    show_fig(fig, path)


def plot_results_bar(out_dir, path):
    p = Path(out_dir) / "results.json"
    if not p.exists():
        return
    res = json.load(open(p, encoding="utf-8"))
    names = [n for n in res if "R@10" in res[n]]
    vals = [res[n]["R@10"] for n in names]
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(names) + 1.5))
    bars = ax.barh(names, vals, color="#5c6bc0")
    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("validation Recall@10")
    ax.set_title("Method comparison (validation split)")
    show_fig(fig, path)


@torch.no_grad()
def review_product_sim(enc_q, enc_d, tok, reviews, docs, device):
    def enc(model, texts, max_len):
        e = tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            return model(e).float()
    r = enc(enc_q, ["query: " + t for t in reviews], 128)
    d = enc(enc_d, ["passage: " + t for t in docs], 256)
    return (r @ d.T).cpu().numpy()


def draw_matching(reviews, prods, sim, title, path, edges_per_review=3):
    R, P = len(reviews), len(prods)
    fig, ax = plt.subplots(figsize=(17, max(7.5, 0.62 * P + 1.8)))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ry = np.linspace(0.88, 0.12, R)
    py = np.linspace(0.93, 0.07, P)
    lx, rx = 0.33, 0.56
    lo, hi = sim.min(), sim.max()

    for i in range(R):
        for j in np.argsort(-sim[i])[:edges_per_review]:
            w = (sim[i, j] - lo) / (hi - lo + 1e-9)
            color = GOLD if prods[j]["is_gold"] else GREY
            ax.plot([lx, rx], [ry[i], py[j]], color=color, lw=0.6 + 4.5 * w, alpha=0.25 + 0.6 * w, zorder=1)
            ax.text(lx + 0.02, ry[i] + (py[j] - ry[i]) * 0.09, f"{sim[i, j]:.2f}", fontsize=6.5,
                    color=color, zorder=3)

    for i, t in enumerate(reviews):
        short = textwrap.shorten(t, 200, placeholder=" …")
        ax.text(lx, ry[i], f"Review {i + 1}\n" + textwrap.fill(short, 58), ha="right", va="center", fontsize=7.8,
                bbox=dict(boxstyle="round,pad=0.4", fc="#e3f2fd", ec="#64b5f6"), zorder=2)

    for j, p in enumerate(prods):
        if p["is_gold"]:
            fc, ec = ("#c8e6c9", GOLD) if p["rank"] <= 10 else ("#ffcdd2", MISS)
        else:
            fc, ec = "#fafafa", "#bdbdbd"
        rank = f"#{p['rank']}" if p["rank"] > 0 else "not retrieved"
        label = f"{rank:>4}  {textwrap.shorten(p['title'], 78, placeholder=' …')}"
        if p["score"] is not None:
            label += f"   (score {p['score']:.2f})"
        if p["is_gold"]:
            label = "★ GOLD  " + label
        ax.text(rx, py[j], label, ha="left", va="center", fontsize=8.3,
                bbox=dict(boxstyle="round,pad=0.35", fc=fc, ec=ec, lw=1.6 if p["is_gold"] else 0.8), zorder=2)

    ax.text(lx, 0.985, "5 reviews (one test-like instance)", ha="right", fontsize=10, weight="bold")
    ax.text(rx, 0.985, "Final top-10 products (edge = review–product cosine similarity)", ha="left",
            fontsize=10, weight="bold")
    fig.suptitle(title, fontsize=12)
    show_fig(fig, path)


def pick_cases(final_rank, base_rank, n):
    """Success: gold at #1 (prefer ones the encoder alone missed). Failure: gold outside top-10."""
    success = [i for i in range(len(final_rank)) if final_rank[i] == 0 and not (0 <= base_rank[i] < 10)]
    success += [i for i in range(len(final_rank)) if final_rank[i] == 0 and i not in success]
    failure = [i for i in range(len(final_rank)) if final_rank[i] >= 10]  # retrieved but ranked low
    failure += [i for i in range(len(final_rank)) if final_rank[i] < 0]   # never retrieved
    return success[:n], failure[:n]


def main(args):
    set_seed()
    device = get_device()
    out = Path(args.out_dir)
    plots = out / "plots"
    data = Data(args.data_dir, val_ratio=args.val_ratio, full_train=args.full_train)
    gold = data.gold("val")

    ranks = collect_rankings(data, args)
    plot_recall_curves(ranks, gold, plots / "recall_at_k.png")
    plot_results_bar(args.out_dir, plots / "results_bar.png")

    final_path = out / args.final / "final_val.npz"
    if not final_path.exists():
        print("No final ranking yet; run the re-ranking stage first for matching graphs.")
        return
    f_idx, f_sc = load_cands(final_path)
    f_rank = gold_rank(f_idx, gold)
    name = encoder_name(args)
    b_rank = gold_rank(ranks[name], gold) if name in ranks else np.full(len(gold), -1)
    success, failure = pick_cases(f_rank, b_rank, args.n_examples)

    enc_dir = first_stage(args) / "encoder"  # shared encoder: the same weights encode reviews and products
    tok = AutoTokenizer.from_pretrained(enc_dir)
    enc_q = enc_d = BiEncoder(str(enc_dir)).to(device).eval()
    val_q = data.queries("val")

    for kind, cases in (("success", success), ("failure", failure)):
        for c in cases:
            q = val_q[c]
            reviews = review_texts(q)
            top = [int(j) for j in f_idx[c, :10] if j >= 0]
            prods = [{"idx": j, "rank": r + 1, "score": float(f_sc[c, r]), "is_gold": j == gold[c],
                      "title": data.catalog[j]["title"] or "(no title)"} for r, j in enumerate(top)]
            if gold[c] not in top:
                r = int(f_rank[c])
                prods.append({"idx": int(gold[c]), "rank": r + 1 if r >= 0 else -1,
                              "score": float(f_sc[c, r]) if r >= 0 else None, "is_gold": True,
                              "title": data.catalog[gold[c]]["title"] or "(no title)"})
            sim = review_product_sim(enc_q, enc_d, tok, reviews,
                                     [doc_text(data.catalog[p["idx"]]) for p in prods], device)
            g_rank = "not retrieved" if f_rank[c] < 0 else f"#{f_rank[c] + 1}"
            title = f"{kind.upper()} — {q['query_id']}: gold = {data.item_ids[gold[c]]} (final rank {g_rank})"
            draw_matching(reviews, prods, sim, title, plots / f"matching_{kind}_{q['query_id']}.png")
            print(f"[{kind}] {q['query_id']} gold: {data.catalog[gold[c]]['title']!r} | "
                  f"top-1: {data.catalog[top[0]]['title']!r}")


if __name__ == "__main__":
    main(parse_args())
