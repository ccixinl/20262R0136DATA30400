"""Stage 2: cross-encoder re-ranking of the first-stage candidates.

The bi-encoder compares two separately computed vectors. The cross-encoder
reads the reviews and the product text together in one input
("[CLS] reviews [SEP] product [SEP]") and outputs one relevance score, so it
can match words of the reviews against words of the product directly. It is
too slow for 50k products, so it only re-ranks the first-stage top-50.

1. Candidates: top-50 of a first-stage folder (--cand_dir: shared_<tag> = shared
   encoder cosine, hybrid_<tag> = cosine + TF-IDF) with its score. (First attempt:
   top-100 gave R@50 0.848 -> 0.879 but val R@10 only 0.687 -> 0.688, with twice
   the inference time, so top-50 stays.)
2. Cross-encoder (ms-marco-MiniLM-L12-v2, trained on MS MARCO only)
   fine-tuned with a listwise learning-to-rank loss: softmax cross-entropy over
   1 gold product + (G-1) negatives sampled from the candidates. Input: the
   first 48 words of every review + 128 words of the product, up to 512 tokens.
   (The first version, MiniLM-L4 with 32 words per review and 256 tokens, was
   weaker than the bi-encoder cosine on its own: val R@10 0.5685 vs 0.6145.)
3. Final score = z(cross-encoder) + w * z(first-stage score); w chosen on
   validation.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from .common import (SEED, Data, clean_text, doc_text, doc_text_clean, get_device, load_cands, recall_at, save_cands,
                     set_seed, shared_budget,
                     update_results, write_submission)
from .plotting import LossTracker


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="project_release")
    p.add_argument("--out_dir", default="outputs")
    p.add_argument("--cand_dir", default="hybrid_msm",
                   help="first-stage folder under out_dir with cands_{labeled,test}.npz (shared_<tag> or "
                        "hybrid_<tag>). To reuse a trained cross-encoder: --model_name outputs/rerank_<tag>/model "
                        "--epochs 0 with the same preprocessing flags it was trained with")
    p.add_argument("--tag", default="hybrid_msm_l12_prep", help="output folder name: outputs/rerank_<tag>")
    p.add_argument("--model_name", default="cross-encoder/ms-marco-MiniLM-L12-v2")
    p.add_argument("--cand_topn", type=int, default=50, help="candidates re-ranked (top-100 gave no gain: val 0.688 vs 0.687)")
    p.add_argument("--epochs", type=int, default=2, help="0 = zero-shot cross-encoder")
    p.add_argument("--group_size", type=int, default=8, help="1 positive + (G-1) negatives")
    p.add_argument("--batch_queries", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--warmup", type=float, default=0.1)
    p.add_argument("--max_len", type=int, default=512)
    p.add_argument("--words_per_review", type=int, default=48)
    p.add_argument("--doc_words", type=int, default=128)
    p.add_argument("--review_share", action="store_true",
                   help="the reviews share one budget (words_per_review x 5) instead of a cap per review")
    p.add_argument("--doc_clean", action="store_true",
                   help="product text without boilerplate and repeated phrases, with per-field budgets")
    p.add_argument("--feat_words", type=int, default=70, help="features budget with --doc_clean")
    p.add_argument("--desc_words", type=int, default=40, help="description budget with --doc_clean")
    p.add_argument("--eval_every", type=int, default=500)
    p.add_argument("--eval_queries", type=int, default=200)
    p.add_argument("--infer_bs", type=int, default=256)
    p.add_argument("--grad_ckpt", action="store_true", help="gradient checkpointing (saves GPU memory, ~30%% slower)")
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--full_train", action="store_true")
    p.add_argument("--plot_every", type=int, default=20)
    p.add_argument("--student_id", default="studentID")
    return p.parse_args(argv)


def zscore(x):
    x = x.astype(np.float64).copy()
    fin = np.isfinite(x)
    xm = np.where(fin, x, np.nan)
    z = (x - np.nanmean(xm, 1, keepdims=True)) / (np.nanstd(xm, 1, keepdims=True) + 1e-6)
    z[~fin] = -1e9
    return z


def order_by(cand_idx, scores):
    o = np.argsort(-scores, axis=1, kind="stable")
    return np.take_along_axis(cand_idx, o, 1), np.take_along_axis(scores, o, 1)


def make_query(query, n, sep=" | ", share=False):
    """First n words of every review, joined (the five reviews share one input)."""
    revs = [clean_text(r.get("text")).split() for r in query["reviews"]]
    caps = shared_budget([len(w) for w in revs], n * len(revs)) if share else [n] * len(revs)
    return sep.join(" ".join(w[:c]) for w, c in zip(revs, caps))


@torch.no_grad()
def rerank(model, tok, q_texts, cand_idx, doc_texts, args, device, desc="rerank"):
    """Score every (query, candidate) pair; -inf for empty slots."""
    model.eval()
    scores = np.full(cand_idx.shape, -np.inf, dtype=np.float32)
    ii, tt = np.nonzero(cand_idx >= 0)
    for s in tqdm(range(0, len(ii), args.infer_bs), desc=desc, leave=False):
        bi, bt = ii[s:s + args.infer_bs], tt[s:s + args.infer_bs]
        enc = tok([q_texts[i] for i in bi], [doc_texts[cand_idx[i, t]] for i, t in zip(bi, bt)],
                  padding=True, truncation="longest_first", max_length=args.max_len,
                  return_tensors="pt").to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(**enc).logits.squeeze(-1)
        scores[bi, bt] = logits.float().cpu().numpy()
    return scores


def train(model, tok, data, lab_idx, lab_q, doc_texts, args, device, out):
    gold_all = data.labeled_gold
    items = [(lab_q[p], gold_all[p], lab_idx[p]) for p in data.train_pos]

    G, Bq = args.group_size, args.batch_queries
    steps_per_epoch = len(items) // Bq
    total = steps_per_epoch * args.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(total * args.warmup), total)
    rng = np.random.RandomState(SEED)
    tracker = LossTracker(f"cross-encoder learning-to-rank (listwise, {args.tag})", out, "reranker", args.plot_every)
    labels = torch.zeros(Bq, dtype=torch.long, device=device)  # gold in column 0

    # Fixed small validation subset to track R@10 during training.
    vp = np.sort(np.random.RandomState(SEED).choice(data.pos("val"), args.eval_queries, replace=False))
    v_cands, v_gold, v_q = lab_idx[vp], gold_all[vp], [lab_q[p] for p in vp]

    def quick_eval(step):
        ranked, _ = order_by(v_cands, rerank(model, tok, v_q, v_cands, doc_texts, args, device, "quick eval"))
        tracker.log_eval(step, f"val R@10 (subset of {len(vp)})", recall_at(ranked, v_gold, ks=(10,))["R@10"])
        model.train()

    quick_eval(0)  # zero-shot cross-encoder as the starting point
    step = 0
    for ep in range(args.epochs):
        model.train()
        perm = rng.permutation(len(items))
        bar = tqdm(range(steps_per_epoch), desc=f"epoch {ep + 1}/{args.epochs}")
        for b in bar:
            pq, pd = [], []
            for i in perm[b * Bq:(b + 1) * Bq]:
                q, g, pool = items[i]
                pool = [int(j) for j in pool if j >= 0 and j != g]
                negs = rng.choice(pool, size=G - 1, replace=len(pool) < G - 1)
                for j in [g, *negs]:  # gold always in column 0
                    pq.append(q)
                    pd.append(doc_texts[j])
            enc = tok(pq, pd, padding=True, truncation="longest_first", max_length=args.max_len,
                      return_tensors="pt").to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(**enc).logits.view(-1, G).float()
            loss = F.cross_entropy(logits, labels[:len(logits)])  # listwise softmax over the group

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            tracker.log(step, loss.item())
            bar.set_postfix(loss=f"{loss.item():.4f}")
            if step % args.eval_every == 0:
                quick_eval(step)
        quick_eval(step)
        (out / "model").mkdir(parents=True, exist_ok=True)
        model.save_pretrained(out / "model")
        tok.save_pretrained(out / "model")
    tracker.close()


def main(args):
    set_seed()
    t0 = time.time()
    device = get_device()
    src = Path(args.out_dir) / args.cand_dir
    out = Path(args.out_dir) / f"rerank_{args.tag}"
    out.mkdir(parents=True, exist_ok=True)
    data = Data(args.data_dir, val_ratio=args.val_ratio, full_train=args.full_train)

    def cands(split):
        idx, sc = load_cands(src / f"cands_{split}.npz")
        return idx[:, :args.cand_topn], sc[:, :args.cand_topn].astype(np.float32)

    lab_idx, lab_cos = cands("labeled")
    t_idx, t_cos = cands("test")
    vpos, v_gold = data.pos("val"), data.gold("val")
    v_idx, v_cos = lab_idx[vpos], lab_cos[vpos]
    print(f"candidates per query: {args.cand_topn}, negatives per query: {args.group_size - 1}, epochs: {args.epochs}, "
          f"review_share: {args.review_share}, doc_clean: {args.doc_clean}")
    update_results(args.out_dir, f"First stage top-{args.cand_topn} (before cross-encoder, {src.name})",
                   recall_at(v_idx, v_gold, ks=(1, 10, 50)))

    if args.doc_clean:
        doc_texts = [doc_text_clean(c, args.doc_words, feat_words=args.feat_words, desc_words=args.desc_words)
                     for c in tqdm(data.catalog, desc="clean products", leave=False)]
    else:
        doc_texts = [doc_text(c, max_words=args.doc_words) for c in data.catalog]
    lab_q = [make_query(q, args.words_per_review, share=args.review_share) for q in data.labeled]
    test_q = [make_query(q, args.words_per_review, share=args.review_share) for q in data.test]

    tok = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=1).to(device)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if args.epochs > 0:
        train(model, tok, data, lab_idx, lab_q, doc_texts, args, device, out)
    name = "listwise" if args.epochs > 0 else ("reused" if Path(args.model_name).exists() else "zero-shot")

    # ---- validation: cross-encoder alone, then pick the fusion weight with the first-stage score
    v_ce = rerank(model, tok, [lab_q[p] for p in vpos], v_idx, doc_texts, args, device, "rerank val")
    update_results(args.out_dir, f"Cross-encoder re-rank ({name}, {args.tag})",
                   recall_at(order_by(v_idx, v_ce)[0], v_gold, ks=(1, 10, 50)))
    best_w, best_r = 0.0, -1.0
    for w in (0.0, 0.25, 0.5, 1.0, 1.5, 2.0):
        r = recall_at(order_by(v_idx, zscore(v_ce) + w * zscore(v_cos))[0], v_gold, ks=(10,))["R@10"]
        print(f"  fusion w={w}: val R@10 = {r:.4f}")
        if r > best_r:
            best_w, best_r = w, r
    v_rank, v_sc = order_by(v_idx, zscore(v_ce) + best_w * zscore(v_cos))
    update_results(args.out_dir, f"Cross-encoder + first-stage score (w={best_w}, {name}, {args.tag})",
                   recall_at(v_rank, v_gold, ks=(1, 10, 50)))
    save_cands(out / "final_val.npz", v_rank, v_sc.astype(np.float32))
    json.dump({"w_cos": best_w}, open(out / "weights.json", "w"), indent=2)

    # ---- test
    t_ce = rerank(model, tok, test_q, t_idx, doc_texts, args, device, "rerank test")
    t_rank, t_sc = order_by(t_idx, zscore(t_ce) + best_w * zscore(t_cos))
    save_cands(out / "final_test.npz", t_rank, t_sc.astype(np.float32))
    write_submission(Path(args.out_dir) / "submissions" / f"rerank_{args.tag}.csv", data.query_ids("test"),
                     t_rank[:, :10], data.item_ids, backup=t_idx)
    print(f"Done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main(parse_args())
