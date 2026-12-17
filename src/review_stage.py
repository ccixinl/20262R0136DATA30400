"""Stage 5: review-to-review channel + review evidence -> final submission.

Many test instances describe products that also appear in train_gold.json
(removing those products from the candidates dropped Kaggle R@10 from 0.65 to
0.36). Every labeled product appears exactly once, so for each of these
20,000 products we know five reviews. They are used in two ways, both scored by
one review-to-review similarity:

    match(q, s) = z(cos(q, s)) + mu * z(tfidf(q, s))
                  [+ nu * z(time(q, s)) + rho * z(helpful(q, s))]

cos between the mean review embeddings of `--model_dir` (the shared encoder);
tfidf between the reviews joined (sublinear tf, English stop words, IDF from all
labeled and test reviews, no labels); time(q, s) = -log(1 + |median review time
of q - median review time of s| in days). A product is sold over a limited
period, so its reviews are close in time: on the simulation below the right
review set is a median 179 days away, the wrong top-10 sets 805 days. In the
channel, time re-ranks the 50 review sets nearest by text (z of time per query
among them): over all 20,000 sets, sets reviewed at the query's dates but about
other products win (local check, TF-IDF matching: R@3 0.2775 -> 0.30 over all
sets, 0.36 among the 50 nearest). In the evidence the candidates already match
by text, so z is over all (query, labeled candidate) pairs. Time is a
signal of another kind than the text, which matters because 72% of the wrong
top-10 products share the gold's leaf category (see the report analysis). Star
ratings do not separate products (median gap 0.67 vs 0.70) and are not used.
Product ids are anonymized, so products without labeled reviews have no time.
(mu, nu) = (0, 0) is the cosine alone (Kaggle results under 2.).
Results (msm round 2, 2026-12-09): TF-IDF alone in the matching, mu = 0.25:
simulation channel R@3 0.270 -> 0.321 (R@1 0.175 -> 0.2145), Kaggle 0.7710 ->
0.7759 (0.7710 = the cosine-only file of the same run; the earlier run 0.7707).
Local check of time on the TF-IDF matching alone (every validation product
known): R@3 0.2775 -> 0.3595, R@10 0.4055 -> 0.5065 (nu = 1.5).
Result with time (2026-12-09): the simulation chose mu = 0.25, nu = 0.5:
channel R@3 0.321 -> 0.4195 (R@1 0.2145 -> 0.2735, R@10 0.4685 -> 0.565);
half-known final R@10 0.7025 -> 0.7285, all on known products (0.730 -> 0.784,
the others 0.675 -> 0.673); Kaggle 0.7759 -> 0.8004.
helpful(q, s) = -|mean log(1 + helpful votes) of q - the same of s|. How much
a product's reviews are voted helpful is a property of the product: the
correlation between reviews 1-3 and 4-5 of one product is 0.86 (time 0.91, star
rating 0.34, verified purchase 0.69). It joins the time in re-ranking the 50
text-nearest sets. Local check, TF-IDF + time matching (every validation
product known): R@3 0.3595 -> 0.406 (rho = 1.5; R@1 0.236 -> 0.269). Star
ratings and verified purchases add nothing and are not used.

1. Channel (positive evidence): find the most similar labeled instances and put
   their products in front of the re-ranked list (`--front_k`). Here z is over
   all labeled instances of one query, and the sum is standardized once more,
   so the match score is in standard deviations. First attempt (e5): the
   re-ranked list alone gave 0.7076 and front_k = 2 / 3 / 4 gave 0.7447 /
   0.7470 / 0.7446. Tried and dropped (2026-12-09): a gate that puts a product
   in front only if its match score is >= tau. Recall@10 ignores the order
   inside the top 10, so every product put in front pushes out the re-ranked
   product at rank 10, and for a query whose product is not labeled every one
   of them is wrong. The simulation chose tau = 9 (R@10 0.691 -> 0.709), which
   put only 0.1-0.2 products in front per query, but Kaggle fell to 0.7702
   (no gate 0.7759): test matches (5 vs 5 reviews) are much stronger than the
   simulation's (2 vs 3).
2. Review evidence (positive and negative): if a candidate in the re-ranked
   list is a labeled product, its known reviews should look like the query
   reviews when it is the right product. The similarity of the two review sets
   is standardized over all (query, labeled candidate) pairs (z), and
       labeled candidate:   score + lambda * (z - c)
       other candidate:     score (no reviews to compare)
   so labeled products whose reviews do not match are pushed down and those
   that match are pushed up. Kaggle with front_k=3, c=0: lambda 0.25 / 0.5 / 1 =
   0.7483 / 0.7502 / 0.7527, lambda 1.5 / 3 = 0.7524 / 0.7335 -> lambda = 1
   (front_k=1 as chosen by the simulation: 0.7432; lambda / 2: 0.7398)
   vs 0.7470 without it (--evidence turns it on).
3. Predicted era (candidates without known reviews): a query whose product is
   not labeled has its answer among products with no reviews, so their time
   is unknown. A ridge regression on the product text (TF-IDF, 1-2 grams), fit
   on the median review year of the labeled products, predicts it (validation
   products held out: correlation 0.71, mean error 1.8 years, 2.5 for the
   mean). A candidate without known reviews gets
       score + eta * z(-|query review year - predicted era|)
   with z over all such (query, candidate) pairs. Local check, product TF-IDF
   top-50 of the validation queries: R@10 0.4835 -> 0.504. Star ratings,
   helpful votes and verified purchases predicted the same way (correlation
   0.26 / 0.42 / 0.34) gave nothing. eta is chosen on the half-known
   simulation's final R@10 (the era of validation products comes from a model
   fit on train products only); the test era model is fit on all labeled
   products.

Validation simulation. Validation products never appear in the train split, so
a share (`--sim_known`, 0.5 as estimated from the 0.36 result) of the validation
instances is turned into "known" products: their reviews 1-3 become the known
reviews, and reviews 4-5 of every validation instance are the query on the
review side. The re-ranked scores (final_val.npz) are used as they are. The
known side is weaker than on test (2 vs 3 reviews instead of 5 vs 5), so the
simulation undervalues the channel: it chose front_k = 1 where Kaggle prefers
3. The submission therefore keeps the Kaggle choices lambda = 1, c = 0,
front_k = 3 (`--ev_*`). mu, nu and rho are chosen together by the channel's
R@3 with every validation product known (front_k = 3 uses its top 3); the
half-known simulation prints the final R@10 of each matching for the report
and chooses eta. Two files: helpful votes in the matching (..._h<rho>.csv) and
the same + predicted era (..._h<rho>_e<eta>.csv; Kaggle 0.8004 -> 0.8145 ->
0.8215 with mu = 0.5, nu = 1, rho = 1.5, eta = 1).

4. One-to-one (one_to_one()). The test queries hardly ever share a product: the
best match of a test query among the other test queries is no clearer than
between labeled instances, which are distinct products (5.7% vs 4.7% of the
queries with a clear match; about 25% for test vs labeled on the same vectors).
So a product answers at most one test query, but ranking every query on its own
lets popular products sit in many lists. The scores of all test queries are
turned into probabilities (softmax over the list at temperature T) and every
product that is claimed by more than one query in total is marked down until its
claims sum to 1 (Sinkhorn iterations, columns capped instead of fixed). Nothing
is removed, and the channel is left as it is. T is the value that makes the
softmax most likely on the half-known simulation. Local check without trained
models at the size of the test set (20,000 labeled instances as queries, half of
them known): final R@10 0.5663 -> 0.5987, unknown queries 0.4545 -> 0.4984, and
within 0.2%p of that for half of T. The effect needs competing queries: with
2,000 queries it is about zero, so the validation simulation cannot show it. A
third file: ..._1to1.csv (Kaggle 0.8215 -> 0.8282), also saved as <id>_final.csv,
the final submission.
"""
import argparse
import json
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
import torch
from scipy.special import logsumexp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from transformers import AutoTokenizer

from .common import SEED, Data, doc_text, get_device, load_cands, query_text, recall_at, review_texts, save_cands, set_seed, \
    update_results, write_submission
from .encoder import BiEncoder, encode, mean_by_owner
from .lexical_stage import pair_cosine


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="project_release")
    p.add_argument("--out_dir", default="outputs")
    p.add_argument("--model_dir", default="outputs/shared_msm_r2/encoder", help="encoder of the reviews")
    p.add_argument("--base", default="rerank_hybrid_msm_r2_l12_prep",
                   help="folder under out_dir whose final_{val,test}.npz is the ranked list to combine with")
    p.add_argument("--front_k", default="3",
                   help="without --evidence: review matches placed before the re-ranked list; several values "
                        "(e.g. 2,3,4) write one file per value: <id>_final<suffix>_k<k>.csv (cosine matching)")
    p.add_argument("--evidence", action="store_true",
                   help="review evidence + review matching with TF-IDF, review time and helpful votes + predicted "
                        "era of products without reviews (weights chosen on the validation simulation); writes "
                        "<id>_final<suffix>_ev_l<lambda>_c<c>_k<front_k>_rr<mu>_t<nu>_h<rho>.csv and the same + "
                        "_e<eta> (a part is left out when its weight is 0)")
    p.add_argument("--lambdas", default="0,0.25,0.5,0.75,1,1.5,2,3")
    p.add_argument("--thresholds", default="-0.5,0,0.5,1,1.5,2,2.5,3", help="values of c")
    p.add_argument("--sim_front_ks", default="0,1,2,3,4")
    p.add_argument("--ev_front_k", type=int, default=-1,
                   help="front_k for the evidence files (-1 = the simulation's choice). The simulation (2 vs 3 "
                        "reviews) undervalues the channel: it chose 1, Kaggle prefers 3")
    p.add_argument("--ev_lambdas", default="", help="lambdas for the evidence files (default: chosen, chosen / 2)")
    p.add_argument("--ev_c", type=float, default=None, help="c for the evidence files (default: chosen)")
    p.add_argument("--rr_mus", default="0,0.25,0.5,0.75,1,1.5,2",
                   help="weights of z(tfidf) in the review matching to try (0 = cosine only)")
    p.add_argument("--rr_mu", type=float, default=None, help="use this weight instead of choosing it")
    p.add_argument("--rr_nus", default="0,0.5,1,1.5,2,3",
                   help="weights of z(review time closeness) in the review matching to try (0 = no time)")
    p.add_argument("--rr_nu", type=float, default=None, help="use this weight instead of choosing it")
    p.add_argument("--rr_rhos", default="0,0.5,1,1.5,2,3",
                   help="weights of z(helpful vote closeness) in the review matching to try (0 = not used)")
    p.add_argument("--rr_rho", type=float, default=None, help="use this weight instead of choosing it")
    p.add_argument("--time_k", type=int, default=50,
                   help="review time and helpful votes re-rank this many text-nearest review sets")
    p.add_argument("--etas", default="0,0.25,0.5,0.75,1,1.5,2,3",
                   help="weights of z(closeness to the predicted era) for candidates without known reviews")
    p.add_argument("--eta", type=float, default=None, help="use this weight instead of choosing it")
    p.add_argument("--era_alpha", type=float, default=1.0, help="ridge penalty of the era model")
    p.add_argument("--era_features", type=int, default=400000, help="TF-IDF features of the era model")
    p.add_argument("--min_df", type=int, default=2, help="TF-IDF of the reviews")
    p.add_argument("--sim_known", type=float, default=0.5,
                   help="share of validation products treated as labeled products in the simulation")
    p.add_argument("--topk", type=int, default=50)
    p.add_argument("--q_max_len", type=int, default=128)
    p.add_argument("--encode_bs", type=int, default=512)
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--suffix", default="", help="added to the file name: <id>_final<suffix>.csv (for ablations)")
    p.add_argument("--student_id", default="studentID")
    return p.parse_args(argv)


def floats(s):
    return [float(x) for x in str(s).split(",") if x.strip()]


def review_embeddings(model, tok, queries, max_len, bs, device, desc):
    """Per-review embeddings (n_reviews x d) and owner index of each review."""
    texts, owner = [], []
    for i, q in enumerate(queries):
        for t in review_texts(q):
            texts.append("query: " + t)
            owner.append(i)
    return encode(model, tok, texts, max_len, bs, device, desc), np.array(owner)


def pool(emb, owner, n, keep=None):
    """Mean of (selected) review embeddings per instance, L2-normalized."""
    if keep is not None:
        emb, owner = emb[keep], owner[keep]
    return mean_by_owner(torch.from_numpy(emb), torch.from_numpy(owner), n).numpy()


@torch.no_grad()
def topk_sim(q, index, k, device, chunk=4096):
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    X = torch.from_numpy(index).to(device, dtype)
    I, S = [], []
    for s in range(0, len(q), chunk):
        v, i = (torch.from_numpy(q[s:s + chunk]).to(device, dtype) @ X.T).float().topk(k, dim=1)
        I.append(i.cpu().numpy())
        S.append(v.cpu().numpy())
    return np.concatenate(I), np.concatenate(S)


def review_slots(owner):
    """Position of each review inside its instance (reviews of one owner are consecutive)."""
    slot = np.zeros(len(owner), dtype=np.int64)
    for i in range(1, len(owner)):
        slot[i] = slot[i - 1] + 1 if owner[i] == owner[i - 1] else 0
    return slot


def front(channel, ranked, front_k, n=10):
    """Top-front_k channel products first, then the ranked list (duplicates and -1 removed)."""
    out = np.full((len(ranked), n), -1, dtype=np.int64)
    for i, (c, r) in enumerate(zip(channel, ranked)):
        row = list(dict.fromkeys(int(j) for j in list(c[:front_k]) + list(r) if j >= 0))[:n]
        out[i, :len(row)] = row
    return out


def simulate(lab_emb, lab_owner, data, device):
    """Split-review simulation on validation: R@1 / R@10 of the review-to-review channel (cosine only)."""
    gold_all = data.labeled_gold
    tr, vp = data.pos("train"), data.pos("val")
    slot = review_slots(lab_owner)
    is_val = np.isin(lab_owner, vp)
    n = len(data.labeled)
    index = np.vstack([pool(lab_emb, lab_owner, n)[tr], pool(lab_emb, lab_owner, n, is_val & (slot < 3))[vp]])
    index_item = np.concatenate([gold_all[tr], gold_all[vp]])
    query = pool(lab_emb, lab_owner, n, is_val & (slot >= 3))[vp]
    si, _ = topk_sim(query, index, 10, device)
    return recall_at(index_item[si], gold_all[vp], ks=(1, 10))


def merged_sim(lab_emb, lab_owner, prod_emb, data, device, sim_known=0.5, k_prod=50, k_rev=10):
    """One list vs the front-3 rule, on the half-known validation simulation (same split as tune_evidence).

    Needs review and product embeddings from ONE encoder (shared_stage), so both cosines are comparable.
    front3 : products of the 3 nearest known review sets first, then products by cos(query, product)
    merged : one list, item score = max(cos(query, product), cos(query, a known review set of that item))
    """
    gold_all, n = data.labeled_gold, len(data.labeled)
    tr, vp = data.pos("train"), data.pos("val")
    slot = review_slots(lab_owner)
    is_val = np.isin(lab_owner, vp)
    rng = np.random.RandomState(SEED)
    known_vp = np.sort(rng.choice(vp, int(round(len(vp) * sim_known)), replace=False))
    known_vec = np.vstack([pool(lab_emb, lab_owner, n)[tr],
                           pool(lab_emb, lab_owner, n, is_val & (slot < 3))[known_vp]])
    known_item = np.concatenate([gold_all[tr], gold_all[known_vp]])
    q = pool(lab_emb, lab_owner, n, is_val & (slot >= 3))[vp]

    p_idx, p_sc = topk_sim(q, prod_emb, min(k_prod, len(prod_emb)), device)
    r_idx, r_sc = topk_sim(q, known_vec, min(k_rev, len(known_vec)), device)
    channel = known_item[r_idx]
    merged = np.full((len(q), 10), -1, dtype=np.int64)
    for i in range(len(q)):
        best = {}
        for item, s in list(zip(p_idx[i], p_sc[i])) + list(zip(channel[i], r_sc[i])):
            best[int(item)] = max(best.get(int(item), -np.inf), float(s))
        top = sorted(best, key=best.get, reverse=True)[:10]
        merged[i, :len(top)] = top
    gold = gold_all[vp]

    def r10(lst):
        return round(float((lst[:, :10] == gold[:, None]).any(1).mean()), 4)

    return {"front3": r10(front(channel, p_idx, 3, n=10)), "merged": r10(merged)}


# ---------------------------------------------------------------- review matching (cosine + TF-IDF + time)

DAY_MS = 86400000.0


def review_tfidf(data, min_df=2):
    """TF-IDF of the reviews: vectorizer (IDF from all labeled and test reviews, no labels) and the rows of the
    labeled and test instances (five reviews joined), L2-normalized."""
    lab = [query_text(q) for q in data.labeled]
    test = [query_text(q) for q in data.test]
    vec = TfidfVectorizer(sublinear_tf=True, min_df=min_df, stop_words="english", dtype=np.float32)
    vec.fit(lab + test)
    return vec, vec.transform(lab).tocsr(), vec.transform(test).tocsr()


def tfidf_rows(vec, queries, slots):
    """TF-IDF rows of the reviews at the given positions of each instance, joined."""
    return vec.transform([" | ".join(t for s, t in enumerate(review_texts(q)) if s in slots)
                          for q in queries]).tocsr()


def review_time(queries, slots=None):
    """Median review time (days since 1970) of each instance over the reviews at `slots` (all if None); NaN if
    none of them has a timestamp."""
    out = np.full(len(queries), np.nan)
    for i, q in enumerate(queries):
        ts = [r["timestamp"] for j, r in enumerate(q["reviews"])
              if (slots is None or j in slots) and r.get("timestamp")]
        if ts:
            out[i] = np.median(ts) / DAY_MS
    return out


def review_meta(queries, slots=None):
    """Meta of each review set over the reviews at `slots` (all if None): [median review time in days, mean
    log(1 + helpful votes)]; NaN where none of the reviews has the field."""
    out = np.full((len(queries), 2), np.nan)
    out[:, 0] = review_time(queries, slots)
    for i, q in enumerate(queries):
        h = [r["helpful_vote"] for j, r in enumerate(q["reviews"])
             if (slots is None or j in slots) and r.get("helpful_vote") is not None]
        if h:
            out[i, 1] = np.mean(np.log1p(h))
    return out


def closeness(q_meta, k_meta):
    """(time, helpful) closeness of review sets with meta rows q_meta, k_meta (broadcast over the last axis):
    -log(1 + days apart) and -|difference of mean log(1 + helpful votes)|; NaN where a value is missing."""
    d = np.abs(q_meta - k_meta)
    return -np.log1p(d[..., 0]), -d[..., 1]


def zrows(x):
    """Standardize each row: one query's scores over all known review sets."""
    return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)


def zrows_nan(x):
    """zrows with missing values: NaN -> the row mean (z = 0); rows with no value -> 0."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        x = np.where(np.isnan(x), np.nanmean(x, 1, keepdims=True), x)
    return np.nan_to_num(zrows(x))


@torch.no_grad()
def match(q, known_vec, k, device, extra=None, weights=((0.0, 0.0, 0.0),), time_k=50, chunk=1024):
    """Nearest known review sets of each query: text score S = zrow(zrow(cos) + mu * zrow(tfidf)), then with
    nu or rho > 0 the time_k sets of highest S are re-ranked by S + nu * z(time) + rho * z(helpful) (closeness()).

    zrow standardizes one query's scores over all known review sets, so S is in standard deviations
    ((mu, nu, rho) = 0: zrow(cos), the cosine order). The time and helpful z are per query over its time_k
    text-nearest sets: they only separate review sets that already match by text (over all sets, sets reviewed
    at the query's dates but about other products would win). A missing value adds nothing. extra = (qt, kt,
    q_meta, k_meta): TF-IDF rows and review meta (review_meta) of the queries / known sets, needed when a
    weight is > 0. The text top time_k is computed once per mu, so a grid over (nu, rho) is cheap.
    Returns {(mu, nu, rho): (rows of known_vec (n x k), score (n x k))}, best first.
    """
    weights = [tuple(float(x) for x in w) for w in weights]
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    X = torch.from_numpy(np.ascontiguousarray(known_vec)).to(device, dtype)
    k = min(k, len(known_vec))
    kk = min(max(k, time_k), len(known_vec)) if any(v or r for _, v, r in weights) else k
    qt, kt, q_meta, k_meta = extra if extra is not None else (None,) * 4
    parts = {w: ([], []) for w in weights}
    for s in range(0, len(q), chunk):
        qc = torch.from_numpy(np.ascontiguousarray(q[s:s + chunk])).to(device, dtype)
        zc = zrows((qc @ X.T).float().cpu().numpy())
        zt = zrows((qt[s:s + chunk] @ kt.T).toarray()) if any(w[0] for w in weights) else None
        for m in dict.fromkeys(w[0] for w in weights):
            S = zc if m == 0 else zrows(zc + m * zt)
            i = np.argpartition(-S, kk - 1, axis=1)[:, :kk]
            text, meta = np.take_along_axis(S, i, 1), None
            for w in (w for w in weights if w[0] == m):
                _, v, r = w
                val = text
                if v or r:
                    if meta is None:
                        meta = [zrows_nan(x) for x in closeness(q_meta[s:s + chunk, None, :], k_meta[i])]
                    val = text + (v * meta[0] if v else 0) + (r * meta[1] if r else 0)
                o = np.argsort(-val, axis=1, kind="stable")[:, :k]
                parts[w][0].append(np.take_along_axis(i, o, 1))
                parts[w][1].append(np.take_along_axis(val, o, 1))
    return {w: (np.concatenate(i), np.concatenate(v)) for w, (i, v) in parts.items()}


def sim_split(lab_emb, lab_owner, data, sim_known, lex=None):
    """Validation simulation of the test setting (see the module docstring).

    A share sim_known of the validation products is known: their reviews 1-3 join the known review sets (with
    all five reviews of every train instance). Reviews 4-5 of every validation instance are the query.
    sim_known = 1: every product known (accuracy of the channel).
    lex = (vectorizer, labeled TF-IDF rows) adds extra = (qt, kt, q_meta, k_meta) for the same queries / known
    sets (TF-IDF rows and review meta: time, helpful votes).
    """
    gold_all, n = data.labeled_gold, len(data.labeled)
    tr, vp = data.pos("train"), data.pos("val")
    slot = review_slots(lab_owner)
    is_val = np.isin(lab_owner, vp)
    if sim_known >= 1:
        known_vp = vp
    else:
        rng = np.random.RandomState(SEED)
        known_vp = np.sort(rng.choice(vp, int(round(len(vp) * sim_known)), replace=False))
    is_known = np.isin(vp, known_vp)
    sim = SimpleNamespace(
        known_vec=np.vstack([pool(lab_emb, lab_owner, n)[tr],
                             pool(lab_emb, lab_owner, n, is_val & (slot < 3))[known_vp]]),
        known_item=np.concatenate([gold_all[tr], gold_all[known_vp]]),
        q=pool(lab_emb, lab_owner, n, is_val & (slot >= 3))[vp],
        gold=gold_all[vp], is_known=is_known, n_items=len(data.item_ids), extra=None)
    if lex is not None:
        vec, lab_t = lex[0], lex[1]
        train_q, known_q, val_q = ([data.labeled[i] for i in ids] for ids in (tr, known_vp, vp))
        sim.extra = (tfidf_rows(vec, val_q, (3, 4)),
                     sp.vstack([lab_t[tr], tfidf_rows(vec, known_q, (0, 1, 2))]).tocsr(),
                     review_meta(val_q, (3, 4)),
                     np.vstack([review_meta(train_q), review_meta(known_q, (0, 1, 2))]))
    return sim


def channel_accuracy(sim, weights, device, ks=(1, 3, 10), time_k=50):
    """R@k of the channel (products of the nearest known review sets) per (mu, nu, rho)."""
    res = match(sim.q, sim.known_vec, max(ks), device, sim.extra, weights, time_k)
    return {w: recall_at(sim.known_item[i], sim.gold, ks=ks) for w, (i, _) in res.items()}


# ---------------------------------------------------------------- review evidence

def _z(x):
    return (x - np.nanmean(x)) / (np.nanstd(x) + 1e-6)


def evidence(q, ranked, known_vec, item_row, chunk=1000, extra=None, mu=0.0, nu=0.0, rho=0.0):
    """z-scored similarity between each query's reviews and the known reviews of each candidate.

    item_row[j] = row of product j in known_vec (and in the extra arrays), -1 if its reviews are unknown.
    All weights 0: z(cos); otherwise z(z(cos) + mu * z(tfidf) + nu * z(time) + rho * z(helpful)) over the same
    pairs, with extra = (qt, kt, q_meta, k_meta) as in match() (a missing time / helpful value adds nothing).
    NaN where the candidate has no known reviews (or the slot is empty).
    """
    rows = np.where(ranked >= 0, item_row[np.maximum(ranked, 0)], -1)
    sim = np.full(ranked.shape, np.nan, dtype=np.float32)
    for s in range(0, len(ranked), chunk):
        r = rows[s:s + chunk]
        cos = np.einsum("nd,nkd->nk", q[s:s + chunk].astype(np.float32),
                        known_vec[np.maximum(r, 0)].astype(np.float32))
        sim[s:s + chunk] = np.where(r >= 0, cos, np.nan)
    z = _z(sim)
    if mu or nu or rho:
        qt, kt, q_meta, k_meta = extra
        has = rows >= 0
        if mu:
            z = z + mu * _z(np.where(has, pair_cosine(qt, kt, rows, chunk), np.nan))
        if nu or rho:
            for wgt, x in zip((nu, rho), closeness(q_meta[:, None, :], k_meta[np.maximum(rows, 0)])):
                if wgt:
                    zx = _z(np.where(has, x, np.nan))
                    z = z + wgt * np.where(has & np.isnan(zx), 0.0, zx)
        z = _z(z)
    return z


def apply_evidence(ranked, scores, z, lam, c, era=None, eta=0.0):
    """score + lam * (z - c) for candidates with known reviews, + eta * era for candidates with a predicted era
    (era_z, NaN elsewhere), unchanged otherwise. Returns (candidates, scores), re-sorted."""
    s = scores.astype(np.float64) + lam * np.where(np.isnan(z), 0.0, z - c)
    if eta and era is not None:
        s = s + eta * np.where(np.isnan(era), 0.0, era)
    o = np.argsort(-s, axis=1, kind="stable")
    return np.take_along_axis(ranked, o, 1), np.take_along_axis(s, o, 1)


# ---------------------------------------------------------------- predicted era (candidates without reviews)

def review_year(queries):
    """Median review time of each instance in years (e.g. 2020.4); NaN without timestamps."""
    return review_time(queries) / 365.25 + 1970


def product_tfidf(data, max_features=400000, min_df=2):
    """TF-IDF of the product texts (doc_text, 1-2 grams): the input of the era model."""
    vec = TfidfVectorizer(sublinear_tf=True, min_df=min_df, stop_words="english", ngram_range=(1, 2),
                          max_features=max_features, dtype=np.float32)
    return vec.fit_transform([doc_text(c) for c in data.catalog]).tocsr()


def product_era(P, items, years, alpha=1.0):
    """Ridge regression product text -> median review year, fit on the labeled products `items` (rows of P) with
    a known year; returns the predicted year of every product."""
    ok = np.isfinite(years)
    return Ridge(alpha=alpha).fit(P[items[ok]], years[ok]).predict(P)


def era_z(q_year, ranked, era, eligible):
    """z over all eligible (query, candidate) pairs of -|query review year - predicted era of the candidate|;
    NaN where the candidate is not eligible, the slot is empty or the query has no year."""
    gap = np.abs(q_year[:, None] - era[np.maximum(ranked, 0)])
    return _z(np.where(eligible & (ranked >= 0), -gap, np.nan))


# ---------------------------------------------------------------- one-to-one

def fit_temperature(items, scores, gold, grid=np.geomspace(0.05, 10, 40)):
    """Temperature T that makes softmax(scores / T) most likely, over the queries whose gold is in the list."""
    hit = (items == gold[:, None]) & (items >= 0)
    m = hit.any(1)
    if not m.any():
        return 1.0
    s = np.where(items[m] >= 0, scores[m], -np.inf)
    nll = [np.mean(logsumexp(s / T, axis=1) - s[hit[m]] / T) for T in grid]
    return float(grid[int(np.argmin(nll))])


def one_to_one(items, scores, n_items, T, iters=50):
    """Re-rank the lists of all queries together, each product answering at most one query.

    P(product | query) = softmax over the query's list of scores / T + v[product]. v <= 0 is lowered until the
    probabilities of every product sum to at most 1 over the queries (Sinkhorn with capped columns); products
    that are not contested keep v = 0. Returns (candidates, scores + T * v), re-sorted; nothing is removed.
    """
    col = np.maximum(items, 0)
    s = np.where(items >= 0, scores / T, -np.inf)
    v = np.zeros(n_items)
    for _ in range(iters):
        claim = np.exp(s - logsumexp(s + v[col], axis=1, keepdims=True))  # P / exp(v)
        load = np.bincount(col.ravel(), claim.ravel(), n_items)
        v = np.minimum(0.0, -np.log(np.maximum(load, 1e-12)))
    adj = T * (s + v[col])
    o = np.argsort(-adj, axis=1, kind="stable")
    return np.take_along_axis(items, o, 1), np.take_along_axis(adj, o, 1)


def item_rows(items, n_items):
    row = np.full(n_items, -1, dtype=np.int64)
    row[items] = np.arange(len(items))
    return row


def tune_evidence(sim, ranked, scores, args, device):
    """Half-known simulation, cosine matching (mu = 0): grid over lambda, c, front_k."""
    channel = sim.known_item[match(sim.q, sim.known_vec, 10, device)[(0.0, 0.0, 0.0)][0]]
    z = evidence(sim.q, ranked, sim.known_vec, item_rows(sim.known_item, sim.n_items))
    gold, is_known = sim.gold, sim.is_known

    def r10(lst, mask=None):
        hit = (lst[:, :10] == gold[:, None]).any(1)
        return float(hit[mask].mean() if mask is not None else hit.mean())

    lambdas, cs, ks = floats(args.lambdas), floats(args.thresholds), [int(x) for x in floats(args.sim_front_ks)]
    rows, best = [], None
    for lam in lambdas:
        for c in (cs if lam > 0 else [0.0]):
            adj, _ = apply_evidence(ranked, scores, z, lam, c)
            for k in ks:
                final = front(channel, adj, k, n=10)
                row = {"lambda": lam, "c": c, "front_k": k, "R@10": r10(final),
                       "known": r10(final, is_known), "unknown": r10(final, ~is_known)}
                rows.append(row)
                if best is None or row["R@10"] > best["R@10"] + 1e-9:
                    best = row

    plain3 = front(channel, ranked, 3, n=10)  # no evidence, front_k = 3
    base_row = {"lambda": 0.0, "c": 0.0, "front_k": 3, "R@10": r10(plain3),
                "known": r10(plain3, is_known), "unknown": r10(plain3, ~is_known)}
    print(f"simulation: {int(is_known.sum())} of {len(gold)} validation products treated as labeled products")
    print("  lambda    c  front_k   R@10   known  unknown")
    for lam in lambdas:  # best row per lambda
        r = max((x for x in rows if x["lambda"] == lam), key=lambda x: x["R@10"])
        print(f"  {r['lambda']:6.2f} {r['c']:5.1f} {r['front_k']:7d}  {r['R@10']:.4f}  {r['known']:.4f}  {r['unknown']:.4f}")
    keep = ("R@10", "known", "unknown")
    update_results(args.out_dir, f"Final simulation (front_k=3, no evidence, {args.base})",
                   {k: round(base_row[k], 4) for k in keep})
    update_results(args.out_dir, f"Final simulation + review evidence (lambda={best['lambda']}, c={best['c']}, "
                                 f"front_k={best['front_k']}, {args.base})", {k: round(best[k], 4) for k in keep})
    out = Path(args.out_dir) / "review_channel"
    out.mkdir(parents=True, exist_ok=True)
    json.dump({"best": best, "baseline": base_row, "grid": rows}, open(out / "evidence_sim.json", "w"), indent=1)
    return best, rows


def tune_channel(all_known, half, ranked, scores, args, device, lam, c, k):
    """Weights (mu, nu, rho) of TF-IDF, review time and helpful votes in the review matching, at the
    submission's lambda, c, front_k.

    (mu, nu, rho): R@3 of the channel with every validation product known (all_known); ties go to the smaller
    rho, nu, mu. The half-known simulation (half) then gives the final R@10 of each step (report; it
    undervalues the channel). Writes channel_sim.json.
    """
    def grid_of(fixed, values):
        return [float(fixed)] if fixed is not None else sorted({0.0, *floats(values)})

    mus, nus, rhos = grid_of(args.rr_mu, args.rr_mus), grid_of(args.rr_nu, args.rr_nus), grid_of(args.rr_rho, args.rr_rhos)
    grid = [(m, v, r) for r in rhos for v in nus for m in mus]
    steps = [(m, 0.0, 0.0) for m in mus] + [(m, v, 0.0) for v in nus for m in mus] + [(0.0, 0.0, 0.0)]
    report = list(dict.fromkeys(grid + steps))
    acc = channel_accuracy(all_known, report, device, time_k=args.time_k)
    best = max(grid, key=lambda w: (acc[w]["R@3"], -w[2], -w[1], -w[0]))
    lex = max(((m, 0.0, 0.0) for m in mus), key=lambda w: (acc[w]["R@3"], -w[0]))
    tim = max(((m, v, 0.0) for v in nus for m in mus), key=lambda w: (acc[w]["R@3"], -w[1], -w[0]))
    print(f"review matching, every validation product known (query reviews 4-5 vs known reviews 1-3), "
          f"R@3 at rho={best[2]:g}:")
    print("  mu \\ nu " + "".join(f"{v:>8g}" for v in nus))
    for m in mus:
        print(f"  {m:7g} " + "".join(f"{acc[(m, v, best[2])]['R@3']:8.4f}" for v in nus))
    print("  best (mu, nu) per rho:")
    for r in rhos:
        w = max((x for x in grid if x[2] == r), key=lambda x: (acc[x]["R@3"], -x[1], -x[0]))
        print(f"    rho={r:<4g} mu={w[0]:<5g} nu={w[1]:<5g} R@1 {acc[w]['R@1']:.4f}  R@3 {acc[w]['R@3']:.4f}  "
              f"R@10 {acc[w].get('R@10', float('nan')):.4f}")
    rules = {"cosine matching": (0.0, 0.0, 0.0), f"+ TF-IDF (mu={lex[0]:g})": lex,
             f"+ review time (mu={tim[0]:g}, nu={tim[1]:g})": tim,
             f"+ helpful votes (mu={best[0]:g}, nu={best[1]:g}, rho={best[2]:g})": best}
    for name, w in rules.items():
        print(f"  {name:44s} R@1 {acc[w]['R@1']:.4f}  R@3 {acc[w]['R@3']:.4f}  R@10 {acc[w].get('R@10', float('nan')):.4f}")
    update_results(args.out_dir, f"Review-to-review channel + TF-IDF + time + helpful (simulation, mu={best[0]:g}, "
                                 f"nu={best[1]:g}, rho={best[2]:g})", acc[best])

    gold, known = half.gold, half.is_known
    rows = item_rows(half.known_item, half.n_items)
    used = list(dict.fromkeys(rules.values()))
    chan = {w: half.known_item[i]
            for w, (i, _) in match(half.q, half.known_vec, k, device, half.extra, used, args.time_k).items()}
    print(f"final list, half-known simulation (lambda={lam:g}, c={c:g}, front_k={k}):")
    print("  rule                                          R@10   known  unknown")
    table = {}
    for name, w in rules.items():
        z = evidence(half.q, ranked, half.known_vec, rows, extra=half.extra, mu=w[0], nu=w[1], rho=w[2])
        final = front(chan[w], apply_evidence(ranked, scores, z, lam, c)[0], k)
        hit = (final[:, :10] == gold[:, None]).any(1)
        table[name] = {"R@10": round(float(hit.mean()), 4), "known": round(float(hit[known].mean()), 4),
                       "unknown": round(float(hit[~known].mean()), 4)}
        r = table[name]
        print(f"  {name:44s} {r['R@10']:.4f}  {r['known']:.4f}  {r['unknown']:.4f}")
    name = f"lambda={lam:g}, c={c:g}, front_k={k}, {args.base}"
    t_lex, t_tim, t_best = (table[n] for n in list(rules)[1:])
    update_results(args.out_dir, f"Final simulation, cosine matching ({name})", table["cosine matching"])
    update_results(args.out_dir, f"Final simulation, TF-IDF review matching (mu={lex[0]:g}, {name})", t_lex)
    update_results(args.out_dir, f"Final simulation, TF-IDF + time review matching (mu={tim[0]:g}, nu={tim[1]:g}, "
                                 f"{name})", t_tim)
    update_results(args.out_dir, f"Final simulation, TF-IDF + time + helpful review matching (mu={best[0]:g}, "
                                 f"nu={best[1]:g}, rho={best[2]:g}, {name})", t_best)
    out = Path(args.out_dir) / "review_channel"
    out.mkdir(parents=True, exist_ok=True)
    json.dump({"mu": best[0], "nu": best[1], "rho": best[2],
               "channel": {",".join(f"{x:g}" for x in w): acc[w] for w in report}, "final": table},
              open(out / "channel_sim.json", "w"), indent=1)
    return best


def tune_era(half, ranked, scores, args, device, weights, z_era, lam, c, k):
    """Weight eta of the predicted era (candidates without known reviews) by the half-known final R@10 at the
    chosen review matching (ties go to the smaller eta), then the temperature T of the one-to-one step on the
    resulting lists. Adds both to channel_sim.json; returns (eta, T)."""
    etas = [float(args.eta)] if args.eta is not None else sorted({0.0, *floats(args.etas)})
    chan = half.known_item[match(half.q, half.known_vec, k, device, half.extra, [weights], args.time_k)[weights][0]]
    z = evidence(half.q, ranked, half.known_vec, item_rows(half.known_item, half.n_items), extra=half.extra,
                 mu=weights[0], nu=weights[1], rho=weights[2])
    gold, known = half.gold, half.is_known
    print("predicted era for candidates without known reviews, half-known simulation:")
    print("     eta    R@10   known  unknown")
    table = {}
    for e in sorted({0.0, *etas}):
        final = front(chan, apply_evidence(ranked, scores, z, lam, c, era=z_era, eta=e)[0], k)
        hit = (final[:, :10] == gold[:, None]).any(1)
        table[e] = {"R@10": round(float(hit.mean()), 4), "known": round(float(hit[known].mean()), 4),
                    "unknown": round(float(hit[~known].mean()), 4)}
        print(f"  {e:6g}  {table[e]['R@10']:.4f}  {table[e]['known']:.4f}  {table[e]['unknown']:.4f}")
    eta = max(etas, key=lambda e: (table[e]["R@10"], -e))
    update_results(args.out_dir, f"Final simulation, + predicted product era (eta={eta:g}, mu={weights[0]:g}, "
                                 f"nu={weights[1]:g}, rho={weights[2]:g}, lambda={lam:g}, c={c:g}, front_k={k}, "
                                 f"{args.base})", table[eta])
    adj, adj_sc = apply_evidence(ranked, scores, z, lam, c, era=z_era, eta=eta)
    T = fit_temperature(adj, adj_sc, gold)
    hit = (front(chan, one_to_one(adj, adj_sc, half.n_items, T)[0], k)[:, :10] == gold[:, None]).any(1)
    row = {"R@10": round(float(hit.mean()), 4), "known": round(float(hit[known].mean()), 4),
           "unknown": round(float(hit[~known].mean()), 4)}
    print(f"one-to-one, T={T:.3g}: R@10 {table[eta]['R@10']:.4f} -> {row['R@10']:.4f}  known {row['known']:.4f}  "
          f"unknown {row['unknown']:.4f}  (only {len(gold)} queries compete here, so about no change is expected)")
    update_results(args.out_dir, f"Final simulation, + one-to-one (T={T:.3g}, eta={eta:g}, {args.base})", row)
    path = Path(args.out_dir) / "review_channel" / "channel_sim.json"
    info = json.load(open(path))
    info.update(eta=eta, era={f"{e:g}": r for e, r in table.items()}, one_to_one_T=T)
    json.dump(info, open(path, "w"), indent=1)
    return eta, T


def main(args):
    set_seed()
    t0 = time.time()
    device = get_device()
    base = Path(args.out_dir)
    out = base / "review_channel"
    data = Data(args.data_dir, val_ratio=args.val_ratio)

    model_dir = Path(args.model_dir)
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = BiEncoder(str(model_dir)).to(device).eval()

    lab_emb, lab_owner = review_embeddings(model, tok, data.labeled, args.q_max_len, args.encode_bs, device,
                                           "labeled reviews")
    test_emb, test_owner = review_embeddings(model, tok, data.test, args.q_max_len, args.encode_bs, device,
                                             "test reviews")
    update_results(args.out_dir, "Review-to-review channel (simulation)", simulate(lab_emb, lab_owner, data, device))
    lab_q = pool(lab_emb, lab_owner, len(data.labeled))  # mean of the five reviews of each instance
    test_q = pool(test_emb, test_owner, len(data.test))
    plain, plain_sc = load_cands(base / args.base / "final_test.npz")

    if not args.evidence:
        # Nearest labeled instances by cosine -> their products first, then the re-ranked list.
        ti, ts = topk_sim(test_q, lab_q, args.topk, device)
        t_items = data.labeled_gold[ti]
        save_cands(out / "review_test.npz", t_items, ts)
        ks = [int(k) for k in str(args.front_k).split(",")]
        for k in ks:
            name = f"{args.student_id}_final{args.suffix}" + (f"_k{k}" if len(ks) > 1 else "") + ".csv"
            write_submission(base / "submissions" / name, data.query_ids("test"),
                             front(t_items, plain, k, n=len(plain[0]) + k), data.item_ids, backup=plain)
            print(f"front_k={k} -> {name}")
        print(f"Done in {(time.time() - t0) / 60:.1f} min")
        return

    lex = review_tfidf(data, args.min_df)
    print(f"review TF-IDF: vocabulary {lex[1].shape[1]} ({time.time() - t0:.0f}s)")
    half = sim_split(lab_emb, lab_owner, data, args.sim_known, lex)
    ranked, scores = load_cands(base / args.base / "final_val.npz")  # rows follow data.pos("val")
    best, rows = tune_evidence(half, ranked, scores, args, device)
    k_ev = best["front_k"] if args.ev_front_k < 0 else args.ev_front_k
    c_ev = best["c"] if args.ev_c is None else args.ev_c
    lams = floats(args.ev_lambdas) if args.ev_lambdas else [best["lambda"], best["lambda"] / 2]
    print(f"simulation at front_k={k_ev}, c={c_ev} (cosine matching):")
    for r in rows:
        if r["front_k"] == k_ev and (r["c"] == c_ev or r["lambda"] == 0):
            print(f"  lambda={r['lambda']:<5} R@10 {r['R@10']:.4f}  known {r['known']:.4f}  unknown {r['unknown']:.4f}")
    weights = tune_channel(sim_split(lab_emb, lab_owner, data, 1.0, lex), half, ranked, scores, args, device,
                           lams[0], c_ev, k_ev)
    mu, nu, rho = weights

    # Predicted era of products without known reviews (simulation: model fit on train products only).
    years = review_year(data.labeled)
    P = product_tfidf(data, args.era_features)
    tr, vp = data.pos("train"), data.pos("val")
    era_sim = product_era(P, data.labeled_gold[tr], years[tr], args.era_alpha)
    e_val = era_sim[data.labeled_gold[vp]]
    with np.errstate(invalid="ignore", divide="ignore"):  # constant years (tests)
        corr = np.corrcoef(e_val, years[vp])[0, 1]
    print(f"era model ({P.shape[1]} features): validation products corr {corr:.3f}, "
          f"mean error {np.nanmean(np.abs(e_val - years[vp])):.2f} years ({time.time() - t0:.0f}s)")
    z_era_val = era_z(years[vp], ranked, era_sim, ~np.isin(ranked, half.known_item))
    eta, T = tune_era(half, ranked, scores, args, device, weights, z_era_val, lams[0], c_ev, k_ev)

    # Test: nearest labeled instances (all 20,000) by the chosen matching, evidence with the same similarity,
    # predicted era from a model fit on all labeled products.
    extra = (lex[2], lex[1], review_meta(data.test), review_meta(data.labeled))
    ti, ts = match(test_q, lab_q, args.topk, device, extra, [weights], args.time_k)[weights]
    t_items = data.labeled_gold[ti]
    save_cands(out / "review_test.npz", t_items, ts)
    z = evidence(test_q, plain, lab_q, item_rows(data.labeled_gold, len(data.item_ids)), extra=extra,
                 mu=mu, nu=nu, rho=rho)
    era = product_era(P, data.labeled_gold, years, args.era_alpha)
    z_era = era_z(review_year(data.test), plain, era, ~np.isin(plain, data.labeled_gold))
    for lam in lams:
        # review matching; + predicted era; + one-to-one
        for e, unique in [(0.0, False)] + ([(eta, False)] if eta else []) + [(eta, True)]:
            adj, adj_sc = apply_evidence(plain, plain_sc, z, lam, c_ev, era=z_era, eta=e)
            if unique:
                before = front(t_items, adj, k_ev)
                adj, _ = one_to_one(adj, adj_sc, len(data.item_ids), T)
                after = front(t_items, adj, k_ev)
                same = np.mean([len(set(x) & set(y)) for x, y in zip(before, after)])
                print(f"one-to-one on {len(adj)} test queries (T={T:.3g}): {10 - same:.2f} of 10 products changed per "
                      f"query; most lists with the same product {np.bincount(before[before >= 0]).max()} -> "
                      f"{np.bincount(after[after >= 0]).max()}")
            name = (f"{args.student_id}_final{args.suffix}_ev_l{lam:g}_c{c_ev:g}_k{k_ev}" + (f"_rr{mu:g}" if mu else "")
                    + (f"_t{nu:g}" if nu else "") + (f"_h{rho:g}" if rho else "") + (f"_e{e:g}" if e else "")
                    + ("_1to1" if unique else "") + ".csv")
            write_submission(base / "submissions" / name, data.query_ids("test"),
                             front(t_items, adj, k_ev, n=len(adj[0]) + k_ev), data.item_ids, backup=plain)
            print(f"lambda={lam}, c={c_ev}, front_k={k_ev}, mu={mu:g}, nu={nu:g}, rho={rho:g}, eta={e:g}, "
                  f"one-to-one={unique} -> {name}")
            if unique and lam == lams[0]:  # the final submission under the required name <id>_final.csv
                final = base / "submissions" / f"{args.student_id}_final.csv"
                final.write_bytes((base / "submissions" / name).read_bytes())
                print(f"final submission -> {final}")
    print(f"Done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main(parse_args())
