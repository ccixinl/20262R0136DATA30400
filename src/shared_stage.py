"""Stage 1 (second attempt): ONE shared encoder for reviews and products (shared bottom).

The first attempt used three encoders: separate review / product encoders (a dual encoder)
and a second review encoder for review-to-review matching. Here one encoder (common.DEFAULT_ENCODER, the MS MARCO BERT-base retriever) does
everything, so every task trains the same weights.

Phase 0 (--catalog_epochs, before any review task): inverse cloze task on the catalog. A random span
of a product's features + description plays a review ("query: ") and must find the rest of the same
product ("passage: ", title and store always kept, the span cut out) among the other products of the
batch. Every one of the 50,000 products takes part, also the 30,000 that are never a training answer.

Phase 1 (--epochs), one loss over the tasks switched on:

  rp  (main)       reviews -> product: InfoNCE, in-batch + 1 hard negative (BM25 top-50; in a second
                   round, from the hybrid top-50 of the first-round encoder: --hard_neg_from hybrid_<tag>)
  rr  (--rr)       review <-> review: the 5 reviews of an instance split into 2 + 3, symmetric InfoNCE;
                   train-split instances of the batch + `test_batch` test instances (no labels)
  pp  (--pp)       product -> product: title + store vs features + description of random catalog
                   products, symmetric InfoNCE (all 50,000 products, also those never in a query)
  adv (--adv)      domain discriminator (reviews vs product text) behind gradient reversal,
                   coefficient beta * DANN schedule

Reviews keep the "query: " prefix and products "passage: ". Validation instances never enter
any loss. Outputs: cands_{labeled,test}.npz (top-200), embeddings and final_{val,test}.npz, so
rerank_stage (--cand_dir shared_<tag>) and review_stage (--base shared_<tag>, --model_dir
outputs/shared_<tag>/encoder) read them unchanged. Progress also goes to train_log.txt.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from .common import (DEFAULT_ENCODER, SEED, Data, clean_text, doc_text, get_device, recall_at, save_cands,
                     set_seed, update_results, write_submission)
from .encoder import BiEncoder, encode_products, flatten_reviews, hard_negative_pool, mean_by_owner, search
from .plotting import LossTracker
from .review_stage import merged_sim, pool, review_embeddings, simulate
from .shared_losses import DomainHead, dann_coeff, domain_loss, info_nce, split_view_means, symmetric_info_nce


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="project_release")
    p.add_argument("--out_dir", default="outputs")
    p.add_argument("--model_name", default=DEFAULT_ENCODER)
    p.add_argument("--tag", default="s1", help="output folder name: outputs/shared_<tag>")
    p.add_argument("--epochs", type=int, default=2, help="review-task epochs; 0 (and no catalog phase) = zero-shot")
    p.add_argument("--catalog_epochs", type=int, default=0, help="phase 0: inverse cloze epochs on the catalog")
    p.add_argument("--catalog_batch", type=int, default=128, help="products per step in phase 0")
    p.add_argument("--batch_size", type=int, default=64, help="train instances per step (x5 reviews)")
    p.add_argument("--rr", action="store_true", help="review <-> review sub task")
    p.add_argument("--pp", action="store_true", help="product -> product sub task")
    p.add_argument("--adv", action="store_true", help="domain discriminator with gradient reversal")
    p.add_argument("--alpha", type=float, default=0.5, help="weight of rr")
    p.add_argument("--gamma", type=float, default=0.5, help="weight of pp")
    p.add_argument("--beta", type=float, default=0.1, help="gradient reversal strength (x DANN schedule)")
    p.add_argument("--test_batch", type=int, default=32, help="test instances added per step for rr")
    p.add_argument("--pp_batch", type=int, default=64, help="catalog products per step for pp")
    p.add_argument("--disc_lr", type=float, default=1e-4)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--warmup", type=float, default=0.1)
    p.add_argument("--temperature", type=float, default=0.05)
    p.add_argument("--hard_neg_topk", type=int, default=50, help="hard negatives from the top-k (0 = off)")
    p.add_argument("--hard_neg_from", default="bm25",
                   help="folder under out_dir whose cands_labeled.npz gives the hard negatives: bm25 (run "
                        "src.bm25_stage first) or hybrid_<tag> (second round, with --model_name "
                        "outputs/shared_<tag>/encoder); zeroshot = retrieval with the untrained encoder")
    p.add_argument("--q_max_len", type=int, default=128, help="tokens per review")
    p.add_argument("--d_max_len", type=int, default=256, help="tokens per product")
    p.add_argument("--encode_bs", type=int, default=256)
    p.add_argument("--topk", type=int, default=200)
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--plot_every", type=int, default=20)
    p.add_argument("--log_every", type=int, default=20, help="steps between lines in train_log.txt")
    p.add_argument("--grad_ckpt", action="store_true", help="gradient checkpointing (needed for BERT-base on 24 GB)")
    p.add_argument("--student_id", default="studentID")
    return p.parse_args(argv)


def product_views(item):
    """Two views of one product for the pp task: (title + store, features + description)."""
    title, store = clean_text(item.get("title")), clean_text(item.get("store"))
    a = title + (f" . Store: {store}" if store else "")
    body = " . ".join(x for x in (clean_text(item.get("features")), clean_text(item.get("description"))) if x)
    return "passage: " + a, "passage: " + (body or a)


def catalog_pair(item, rng, min_words=10, max_words=60):
    """Inverse cloze pair of one product for phase 0: (pseudo-review, passage).

    The pseudo-review is one random span of 10-60 words of features + description (the whole body if
    it is shorter); the passage is title + store + the body without that span.
    """
    title, store = clean_text(item.get("title")), clean_text(item.get("store"))
    head = title + (f" . Store: {store}" if store else "")
    body = " . ".join(x for x in (clean_text(item.get("features")), clean_text(item.get("description"))) if x)
    words = body.split()
    if not words:
        return "query: " + title, "passage: " + head
    n = min(len(words), rng.randint(min_words, max_words + 1))
    s = rng.randint(0, len(words) - n + 1)
    rest = words[:s] + words[s + n:]
    return "query: " + " ".join(words[s:s + n]), "passage: " + head + (" . " + " ".join(rest) if rest else "")


class Log:
    """Prints and appends to train_log.txt (notebook output is lost when the browser disconnects)."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("", encoding="utf-8")

    def __call__(self, msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def tasks(args):
    return ["rp"] + [t for t in ("rr", "pp", "adv") if getattr(args, t)]


def run_kind(args):
    """Label of the run in results.json, e.g. 'zero-shot', 'catalog', 'rp+rr', 'catalog -> rp+rr'."""
    review = "+".join(tasks(args)) if args.epochs > 0 else ""
    if args.catalog_epochs > 0:
        return "catalog" + (f" -> {review}" if review else "")
    return review or "zero-shot"


def embed_all(model, tok, data, args, device):
    prod = encode_products(model, tok, data, args, device)
    lab_r, lab_owner = review_embeddings(model, tok, data.labeled, args.q_max_len, args.encode_bs * 2, device,
                                         "labeled reviews")
    return prod, lab_r, lab_owner


def evaluate(prod, lab_r, lab_owner, data, device):
    """Validation retrieval, review-channel simulation and one-list simulation, all from one encoder."""
    lab_q = pool(lab_r, lab_owner, len(data.labeled))
    idx, _ = search(lab_q[data.pos("val")], prod, min(100, len(prod)), device)
    return (recall_at(idx, data.gold("val"), ks=(1, 10, 50, 100)), simulate(lab_r, lab_owner, data, device),
            merged_sim(lab_r, lab_owner, prod, data, device))


def fmt(d):
    return " ".join(f"{k}={v:.4f}" for k, v in d.items())


def tokenize(tok, texts, max_len, device):
    return tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)


def train_catalog(model, tok, data, args, device, out, log):
    """Phase 0: inverse cloze task on all catalog products (in-batch negatives), then one validation pass."""
    B = min(args.catalog_batch, len(data.catalog))
    steps_per_epoch = len(data.catalog) // B
    total = steps_per_epoch * args.catalog_epochs
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(total * args.warmup), total)
    rng = np.random.RandomState(SEED + 1)  # own stream: phase 1 sampling stays as without phase 0
    tracker = LossTracker("catalog phase (inverse cloze)", out, "catalog", args.plot_every)
    log(f"catalog phase: {len(data.catalog)} products, {steps_per_epoch} steps x {args.catalog_epochs} epochs")

    step = 0
    for ep in range(args.catalog_epochs):
        model.train()
        perm = rng.permutation(len(data.catalog))
        total_loss = 0.0
        for b in tqdm(range(steps_per_epoch), desc=f"catalog epoch {ep + 1}/{args.catalog_epochs}"):
            pairs = [catalog_pair(data.catalog[j], rng) for j in perm[b * B:(b + 1) * B]]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                q = model(tokenize(tok, [p[0] for p in pairs], args.q_max_len, device))
                d = model(tokenize(tok, [p[1] for p in pairs], args.d_max_len, device))
                loss = info_nce(q, d, args.temperature)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            total_loss += loss.item()
            tracker.log(step, loss.item())
            if step % args.log_every == 0:
                log(f"catalog step {step}/{total} loss={loss.item():.4f}")
        log(f"catalog epoch {ep + 1} train mean loss={total_loss / steps_per_epoch:.4f}")
    tracker.close()

    model.eval()
    last = embed_all(model, tok, data, args, device)
    ret, sim, one = evaluate(*last, data, device)
    log(f"after catalog phase: val {fmt(ret)} | review channel sim {fmt(sim)} | one-list sim {fmt(one)}")
    update_results(args.out_dir, f"Shared encoder ({args.tag}, after catalog phase)", ret)
    model.save(out / "encoder", tok)
    return last


def train(model, head, tok, data, args, device, out, log):
    pos = data.train_pos
    queries = [data.labeled[p] for p in pos]
    gold = data.labeled_gold[pos]
    doc_texts = ["passage: " + doc_text(c) for c in data.catalog]
    views = [product_views(c) for c in data.catalog] if args.pp else None
    hard = hard_negative_pool(model, tok, data, args, device) if args.hard_neg_topk > 0 else None

    B = args.batch_size
    steps_per_epoch = len(queries) // B
    total = steps_per_epoch * args.epochs
    groups = [{"params": model.parameters(), "lr": args.lr}]
    if head is not None:
        groups.append({"params": head.parameters(), "lr": args.disc_lr})
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(total * args.warmup), total)
    rng = np.random.RandomState(SEED)
    gen = torch.Generator().manual_seed(SEED)
    tracker = LossTracker(f"shared encoder ({' + '.join(tasks(args))})", out, "shared", args.plot_every)
    n_test_step = min(args.test_batch, len(data.test)) if args.rr else 0
    log(f"train: {len(queries)} instances, {steps_per_epoch} steps x {args.epochs} epochs, tasks {tasks(args)}")

    step, last = 0, None
    for ep in range(args.epochs):
        model.train()
        perm = rng.permutation(len(queries))
        sums = {}
        bar = tqdm(range(steps_per_epoch), desc=f"epoch {ep + 1}/{args.epochs}")
        for b in bar:
            bi = perm[b * B:(b + 1) * B]
            batch = [queries[i] for i in bi]
            if n_test_step:
                batch += [data.test[i] for i in rng.choice(len(data.test), n_test_step, replace=False)]
            q_texts, owner = flatten_reviews(batch)
            owner_t = torch.tensor(owner, device=device)
            pos_docs = gold[bi]
            doc_ids = [pos_docs]
            if hard is not None:
                doc_ids.append(np.array([rng.choice(hard[i]) if hard[i] else rng.randint(len(doc_texts))
                                         for i in bi]))
            doc_ids = np.concatenate(doc_ids)
            pp_ids = rng.choice(len(data.catalog), min(args.pp_batch, len(data.catalog)), replace=False) \
                if args.pp else None

            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                r_emb = model(tokenize(tok, q_texts, args.q_max_len, device))
                d_emb = model(tokenize(tok, [doc_texts[j] for j in doc_ids], args.d_max_len, device))
                sets = mean_by_owner(r_emb, owner_t, len(batch))
                q_emb = sets[:len(bi)]
                did = torch.tensor(doc_ids, device=device)
                false_neg = did[None, :] == torch.tensor(pos_docs, device=device)[:, None]
                false_neg[torch.arange(len(bi)), torch.arange(len(bi))] = False
                parts = {"rp": info_nce(q_emb, d_emb, args.temperature, false_neg)}
                loss = parts["rp"]
                if args.rr:
                    a, v = split_view_means(r_emb, owner_t, len(batch), gen)
                    parts["rr"] = symmetric_info_nce(a, v, args.temperature)
                    loss = loss + args.alpha * parts["rr"]
                if args.pp:
                    ea = model(tokenize(tok, [views[j][0] for j in pp_ids], args.d_max_len, device))
                    eb = model(tokenize(tok, [views[j][1] for j in pp_ids], args.d_max_len, device))
                    parts["pp"] = symmetric_info_nce(ea, eb, args.temperature)
                    loss = loss + args.gamma * parts["pp"]
                if args.adv:
                    parts["adv"], acc = domain_loss(head, sets, d_emb, args.beta * dann_coeff(step / total))
                    loss = loss + parts["adv"]

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            vals = {k: v.item() for k, v in parts.items()}
            if args.adv:
                vals["adv_acc"] = acc
            for k, v in vals.items():
                sums[k] = sums.get(k, 0.0) + v
            tracker.log(step, loss.item(), {k: v for k, v in vals.items() if k != "adv_acc"})
            bar.set_postfix(loss=f"{loss.item():.4f}")
            if step % args.log_every == 0:
                log(f"step {step}/{total} loss={loss.item():.4f} {fmt(vals)}")

        log(f"epoch {ep + 1} train means: {fmt({k: v / steps_per_epoch for k, v in sums.items()})}")
        last = embed_all(model, tok, data, args, device)
        ret, sim, one = evaluate(*last, data, device)
        log(f"epoch {ep + 1} val {fmt(ret)} | review channel sim {fmt(sim)} | one-list sim {fmt(one)}")
        for k, v in {**ret, **{f"sim {k}": v for k, v in sim.items()}, "one-list merged": one["merged"],
                     "one-list front3": one["front3"]}.items():
            tracker.log_eval(step, k, v)
        model.save(out / "encoder", tok)  # checkpoint every epoch (survives an auto-stop)
    tracker.close()
    return last


def main(args):
    set_seed()
    t0 = time.time()
    device = get_device()
    out = Path(args.out_dir) / f"shared_{args.tag}"
    log = Log(out / "train_log.txt")
    log(f"shared_{args.tag}: model {args.model_name}, run {run_kind(args)}, alpha {args.alpha}, gamma {args.gamma}, "
        f"beta {args.beta}, epochs {args.epochs}, batch {args.batch_size}"
        + (f", catalog epochs {args.catalog_epochs} (batch {args.catalog_batch})" if args.catalog_epochs else ""))
    data = Data(args.data_dir, val_ratio=args.val_ratio)

    tok = AutoTokenizer.from_pretrained(args.model_name)
    model = BiEncoder(args.model_name).to(device)
    if args.grad_ckpt:
        model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    head = DomainHead(model.dim).to(device) if args.adv else None
    last = None
    if args.catalog_epochs > 0:
        last = train_catalog(model, tok, data, args, device, out, log)
    if args.epochs > 0:
        last = train(model, head, tok, data, args, device, out, log)
    model.save(out / "encoder", tok)
    model.eval()

    prod, lab_r, lab_owner = last if last is not None else embed_all(model, tok, data, args, device)
    ret, sim, one = evaluate(prod, lab_r, lab_owner, data, device)
    update_results(args.out_dir, f"Shared encoder ({args.tag})", {**ret, "tasks": run_kind(args)})
    update_results(args.out_dir, f"Review-to-review channel (simulation, shared_{args.tag})", sim)
    update_results(args.out_dir, f"One-list simulation (shared_{args.tag})", one)

    np.save(out / "product_emb.npy", prod.astype(np.float16))
    lab_q = pool(lab_r, lab_owner, len(data.labeled))
    test_r, test_owner = review_embeddings(model, tok, data.test, args.q_max_len, args.encode_bs * 2, device,
                                           "test reviews")
    test_q = pool(test_r, test_owner, len(data.test))
    n_final = min(50, args.topk)
    for split, q in (("labeled", lab_q), ("test", test_q)):
        np.save(out / f"review_emb_{split}.npy", q.astype(np.float16))
        idx, sc = search(q, prod, min(args.topk, len(prod)), device)
        save_cands(out / f"cands_{split}.npz", idx, sc)
        if split == "labeled":
            vp = data.pos("val")
            save_cands(out / "final_val.npz", idx[vp, :n_final], sc[vp, :n_final])
        else:
            save_cands(out / "final_test.npz", idx[:, :n_final], sc[:, :n_final])
            write_submission(Path(args.out_dir) / "submissions" / f"shared_{args.tag}.csv",
                             data.query_ids("test"), idx[:, :10], data.item_ids)
    log(f"done in {(time.time() - t0) / 60:.1f} min: val {fmt(ret)} | sim {fmt(sim)} | one-list {fmt(one)}")


if __name__ == "__main__":
    main(parse_args())
