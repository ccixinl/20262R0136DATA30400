# Which Product Are These Reviews About? (DATA304 Final Project)

Given five reviews of one product, return the 10 most likely product IDs from a
50,000-item catalog. Metric: Recall@10.

Final submission: `<id>_final.csv` = `<id>_final_hybrid_msm_r2_l12_prep_ev_l1_c0_k3_rr0.5_t1_h1.5_e1_1to1.csv` (Kaggle **0.8282**; μ = 0.5, ν = 1, ρ = 1.5, η = 1 and the one-to-one temperature chosen on validation; scores in [Results](#results)).

## Pipeline

```
                        ┌─ shared encoder (MS MARCO BERT-base, one set of weights) ─┐
                        │  phase 0: catalog, span of a product → rest of the product │
5 reviews ──────────────┤  phase 1: reviews → product  +  review ↔ review           ├─ cosine ─┐
catalog (50,000) ───────┤           hard negatives: BM25 top-50                     │          │
                        │  round 2: same tasks, hard negatives: hybrid top-50 ◄──────┼── (1b) ──┤
                        └────────────────────────────────────────────────────────────┘          ▼
                              │                  TF-IDF (reviews vs product text) ──► hybrid = z(cos) + μ·z(tfidf)
                              │                                                       top-50 over all 50,000
                              │                                                                 │
                              │                        cross-encoder (MiniLM-L12, listwise LTR) ◄┘
                              │                        score = z(CE) + w·z(hybrid)
                              │                                 │
                              └─ review channel: 3 most similar labeled instances → their products first
                                 review evidence: labeled candidates + λ·z(sim of their 5 known reviews)
                                 review sim = z(cos) + μ·z(TF-IDF) + ν·z(review time) + ρ·z(helpful votes)
                                 no reviews: + η·z(closeness to the era predicted from the product text)
                                 one-to-one: products claimed by several test queries are marked down
                                                                 └─► top-10
```

| Stage | File | What it does |
|---|---|---|
| 0 | `src/bm25_stage.py` | BM25 (title ×2 + store + features + description, k1 1.2, b 0.75): report baseline, and its top-50 per training instance are the hard negatives of stage 1. |
| 1 | `src/shared_stage.py` | One encoder from `sentence-transformers/msmarco-bert-base-dot-v5` (mean pooling) for reviews ("query: ", 128 tokens each, averaged over the five) and products ("passage: ", title + store + features + description, 256 tokens). **Phase 0, catalog** (2 epochs): inverse cloze task on all 50,000 products. A random 10–60-word span of features + description is the query, and the rest of the same product (title, store, remaining text) is its positive against the other 127 products of the batch. **Phase 1** (3 epochs), two tasks on the same weights: **reviews → product** (InfoNCE, τ = 0.05, 64 instances per batch, in-batch negatives + 1 hard negative from the BM25 top-50) and **review ↔ review** (the five reviews of an instance split 2 + 3, symmetric InfoNCE, train-split and test instances, no labels). Saves the top-200 per instance. |
| 2 | `src/rerank_stage.py` | Cross-encoder `cross-encoder/ms-marco-MiniLM-L12-v2` trained on the round-2 hybrid top-50, listwise softmax loss over 1 gold + 7 negatives, 2 epochs, 512 tokens. Input preprocessing (`--review_share --doc_clean`): the five reviews share one 240-word budget; product text without sales boilerplate and repeated phrases, with per-field budgets so the description is kept. Final score = z(CE) + w·z(hybrid score), w chosen on validation (w = 1.5). |
| 3 | `src/review_stage.py` | Review channel with the round-2 encoder: the products of the 3 most similar labeled instances are placed first. Review evidence (`--evidence`): a candidate that is a labeled product gets score + λ·(z − c), z = standardized similarity between its five known reviews and the query reviews (λ = 1, c = 0). Review similarity = z(cosine of the mean review embeddings) + μ·z(TF-IDF of the reviews joined) + ν·z(−log(1 + days between the median review times)): a product is sold over a limited period, so its reviews are close in time (simulation: right review set a median 179 days away, wrong top-10 sets 805 days). In the channel, time re-ranks the 50 review sets nearest by text (TF-IDF matching alone, every validation product known: R@3 0.2775 → 0.362). (μ, ν) chosen together by the channel's simulation R@3 (μ = 0.25, ν = 0.5). Helpful votes: −|difference of mean log(1 + helpful votes)| joins the time (a product property: correlation 0.86 between reviews 1-3 and 4-5 of one product; local check R@3 0.3595 → 0.406). Predicted era: candidates without known reviews (the answers of queries whose product is not labeled) get + η·z(−|query review year − era|), the era predicted by a ridge regression on the product text fit on the labeled products' review years (validation correlation 0.71); η chosen on the simulation's final R@10. Star ratings and verified purchases add nothing. One-to-one: test queries hardly ever share a product (a test query's best match among the other test queries is no clearer than between distinct labeled products), so a product answers at most one query; list scores become probabilities (softmax at T, fit on the simulation) and a product whose probabilities sum to more than 1 over all test queries is marked down (Sinkhorn with capped columns). Local check without trained models, 20,000 queries: final R@10 0.566 → 0.599. Writes three files, `..._k3_rr<μ>_t<ν>_h<ρ>.csv`, `..._h<ρ>_e<η>.csv` and `..._e<η>_1to1.csv`. Tried and dropped: a gate that puts a channel product first only if its similarity is ≥ τ (Kaggle 0.7702 vs 0.7759). |
| 1b | `src/hybrid_stage.py` | Hybrid candidates on CPU: z(cosine) + μ·z(TF-IDF) over all 50,000 products (z per query over the catalog), from the embeddings saved by stage 1. TF-IDF: five reviews joined vs title ×2 + store + features + description, sublinear tf, English stop words. μ chosen on validation by R@50 (μ = 0.15). |
| 1c | `src/shared_stage.py`, `src/hybrid_stage.py` | Encoder round 2: continues from the stage-1 weights (no catalog phase), same two tasks, 2 epochs, lr 1e-5, with the hard negative drawn from the stage-1b hybrid top-50 minus the gold (the products the system actually confuses). Then stage 1b again on the round-2 embeddings. Stages 2 and 3 use the round-2 encoder and its hybrid. |
| – | `src/encoder.py`, `src/shared_losses.py` | Bi-encoder (mean pooling + L2), encoding, search, BM25 hard negatives; the contrastive losses. |
| – | `src/visualize.py`, `src/analyze.py` | Recall@k curves, review–product matching graphs; validation error analysis. |

All reviews are used (verified or not). Timestamps and helpful votes are used in stage 3 only; ratings are not used.
Validation = 10% of `train_gold.json` (seed 42). Training curves are plotted live in the notebook and saved under `outputs/`.

### Why the review-to-review channel
(Numbers from the first attempt, which used an e5 encoder.) Every product answers at most one instance inside `train_gold.json`, but not on the test side: removing
products that answer a training instance raised validation R@10 (0.63 → 0.72) yet dropped Kaggle R@10
(0.65 → 0.36). So many test products also appear in `train_gold.json`, and their five labeled reviews are
the best evidence for them. Validation products never occur in the train split, so the channel is measured
with a split-review simulation (validation reviews 4–5 as query, reviews 1–3 added to the index).

## Pretrained models

The honor code forbids models fine-tuned on Amazon product data.

| Model | Training data (source) |
|---|---|
| `sentence-transformers/msmarco-bert-base-dot-v5` (110M params) | `bert-base-uncased` (BookCorpus + English Wikipedia; Devlin et al., 2019), then about 500K (query, passage) pairs of MS MARCO passage ranking (model card). |
| `cross-encoder/ms-marco-MiniLM-L12-v2` | MS MARCO passage ranking only (model card); base `microsoft/MiniLM-L12-H384-uncased`. |

Excluded: `intfloat/e5-*-v2` (its training data is not documented: the card only cites the v1 paper; course ruling), `sentence-transformers/all-*` (trained with Amazon reviews / AmazonQA) and BGE (C-Pack uses Amazon review pairs).
No external LLM API is used.

## How to reproduce

Environment: AWS SageMaker notebook, kernel `conda_pytorch`, 1× NVIDIA L4 (24 GB). PyTorch is preinstalled.
Total GPU time ≈ 3.5 hours (stage 0 ~20 min, stage 1 ~75 min, stage 1b ~3 min on CPU, stage 1c ~45 min, stage 2 ~85 min, stage 3 ~6 min).

1. Clone this repository into `/home/ec2-user/SageMaker/`.
2. Put the course data (`catalog.json`, `train_gold.json`, `test_queries.json`, `category_taxonomy.txt`) in `project_release/`.
3. Run everything:

```bash
bash run.sh                      # STUDENT_ID defaults to 2024320005
```

or open `pipeline.ipynb`, run the setup cells, then sections 0 → 1 → 1b → 1c → 2 → 3 (same steps, with live plots).

Outputs:
- `outputs/submissions/<id>_final.csv`: final Kaggle submission (a copy of `<id>_final_hybrid_msm_r2_l12_prep_ev_l1_c0_k3_rr0.5_t1_h1.5_e1_1to1.csv`)
- `outputs/results.json`: validation metrics of every stage
- `outputs/plots/`: Recall@k curves and matching graphs

Seeds are fixed to 42 (`random`, `numpy`, `torch`, `torch.cuda`).

## Results

Validation R@10 (2,000 held-out instances) and Kaggle public R@10.

| Method | Val R@10 | Kaggle R@10 |
|---|---|---|
| BM25 (`bm25.csv`) ¹ | 0.3375 | 0.3721 |
| Lexical TF-IDF alone (`src/lexical_stage.py`, no submission) | 0.5250 | – |
| Dense, zero-shot MS MARCO BERT (`shared_msm_zs.csv`) | – | 0.2927 |
| Shared encoder, catalog phase + fine-tuned (`shared_msm.csv`) | 0.5895 | 0.6174 |
| + TF-IDF hybrid candidates (`hybrid_msm.csv`) | 0.6750 | 0.6920 |
| + encoder round 2 with hybrid hard negatives (`hybrid_msm_r2.csv`) ³ | – | 0.7133 |
| + cross-encoder re-rank (listwise LTR), fused (`rerank_hybrid_msm_r2_l12_prep.csv`) | 0.7175 | 0.7471 |
| + review-to-review channel + review evidence, cosine matching (`..._ev_l1_c0_k3.csv`) | – | 0.7707 ⁵ |
| + TF-IDF in the review matching, μ = 0.25 (`..._k3_rr0.25.csv`) ⁴ | – | 0.7759 |
| + review time in the review matching, ν = 0.5 (`..._k3_rr0.25_t0.5.csv`) ⁴ | – | 0.8004 |
| + helpful votes in the review matching, μ = 0.5, ν = 1, ρ = 1.5 (`..._k3_rr0.5_t1_h1.5.csv`) ⁴ | – | 0.8145 |
| + predicted era of products without reviews, η = 1 (`..._h1.5_e1.csv`) ⁴ | – | 0.8215 |
| + one-to-one over the test queries (`..._h1.5_e1_1to1.csv` = `<id>_final.csv`, final) | – | **0.8282** |
| Tried: + gate on the channel, τ = 9 (`..._k3_rr0.25_g9.csv`) ⁴ | – | 0.7702 (not used) |
| Ablation: round 1 only, re-ranked (`rerank_hybrid_msm_l12_prep.csv`) | 0.7165 | 0.7376 |
| Ablation: round 1 only, + review channel + evidence | – | 0.7630 |
| Ablation: cross-encoder on the shared top-50, no hybrid (`rerank_msm_l12_prep.csv`) | 0.6905 | 0.7149 |
| Ablation: same, + review channel + evidence | – | 0.7498 |
| Ablation: plain `bert-base-uncased`, no catalog phase, 4 epochs (`shared_bert.csv`) | – ² | 0.5305 |

¹ From the first attempt (same BM25 settings); re-measured in section 0.
² In `outputs/results.json` of that run (`Shared encoder (bert)`).
³ Validation R@50 (what the cross-encoder can reach) 0.885 → 0.8955. After the cross-encoder, validation R@10 was flat (0.7165 → 0.7175) while Kaggle rose at both later stages (+0.95%p, +0.77%p).

⁴ Simulation in `outputs/results.json` (`Final simulation, ...`) and `outputs/review_channel/channel_sim.json` (channel R@3 per μ, ν, ρ; final R@10 per η). Channel R@3 with every validation product known: cosine 0.270, + TF-IDF 0.321, + review time 0.4195, + helpful votes 0.465. Final R@10 with half of them known: 0.692 → 0.7025 → 0.7285 → 0.7425, + predicted era 0.7525; the time gain is all on known products (0.730 → 0.784, the others 0.675 → 0.673), close to the Kaggle gain (+2.45%p). The simulation matches 2 against 3 reviews where test matches 5 against 5, so it undervalues the channel: the gate it chose (τ = 9) lowered Kaggle.

⁵ The same file of the run that wrote `..._rr0.25.csv` scored 0.7710 (run-to-run difference 0.03%p).

Validation cannot measure the review channel directly (validation products are never labeled products), so those rows have Kaggle scores only.

Explored in the first attempt (e5 encoder) and not used (no gain, or within noise): BM25 + RRF candidates, MLP extractor on frozen embeddings
(replaced by the cross-encoder), category multi-task loss and category label
propagation, self-training with pseudo-labels, one-to-one assignment between test and labeled instances (dual softmax; not the one-to-one among test queries of stage 3), pairwise / pointwise LTR
losses, review window and subset augmentation, per-review max aggregation, top-100 candidates, 15 negatives,
front_k 2 / 4, candidate union with the review path (+55 min), product-view and
domain-adversarial tasks on top of the shared encoder (`src/shared_stage.py --pp --adv`), separate review / product
encoders plus a separately fine-tuned review encoder (the first attempt's structure; shared is 4x faster).

Tried in this attempt: lexical TF-IDF score added after the cross-encoder (`src/lexical_stage.py`, notebook section 2b):
val R@10 0.6905 → 0.6975, cross-fitted gain +0.6%p (95% interval −0.2 .. +1.45), below the 1%p bar, so not used.
The same TF-IDF before the cross-encoder (hybrid candidates, stage 1b) gave +2.3%p (re-ranked) and +1.3%p (final) on Kaggle.
Also tried and not used (validation simulation; bar: +1%p held out, decided before the run): telling known from unknown queries by their best review match (skip the channel / move labeled candidates; +0.40%p ± 0.39, a known query whose best match is wrong looks like an unknown one, AUC 0.47); self-training the cross-encoder on confident test predictions (only 1,847 predictions of unlabeled products at 85% precision, fewer than the 3,000 required).
Report baselines: `src/bm25_stage.py` (BM25) and `src/shared_stage.py --epochs 0` (zero-shot dense).
