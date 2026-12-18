# Which Product Are These Reviews About? (DATA304 Final Project)

Given five reviews of one product, return the 10 most likely products from a catalog of 50,000.
The metric is Recall@10.

**Final result: Kaggle public Recall@10 = 0.8282**, file `outputs/submissions/<id>_final.csv`.

Contents: [How to reproduce](#how-to-reproduce) · [Pipeline](#pipeline) · [Stage details](#stage-details) ·
[Results](#results) · [Pretrained models](#pretrained-models) · [Repository layout](#repository-layout)

## How to reproduce

**Environment.** AWS SageMaker notebook, kernel `conda_pytorch` (PyTorch preinstalled), one NVIDIA L4 GPU (24 GB).
The whole run takes about 4 hours.

**Steps.**

1. Clone this repository into `/home/ec2-user/SageMaker/`.
2. Put the course data in `project_release/`: `catalog.json`, `train_gold.json`, `test_queries.json`,
   `category_taxonomy.txt`.
3. Run everything:

```bash
bash run.sh                      # STUDENT_ID defaults to 2024320005
```

Or open `pipeline.ipynb`, run the setup cells, then sections 0 → 1 → 1b → 1c → 2 → 3.
The notebook runs the same steps and shows the training curves live.

**Outputs.**

| File | Content |
|---|---|
| `outputs/submissions/<id>_final.csv` | Final Kaggle submission (a copy of `<id>_final_hybrid_msm_r2_l12_prep_ev_l1_c0_k3_rr0.5_t1_h1.5_e1_1to1.csv`) |
| `outputs/results.json` | Validation metrics of every stage |
| `outputs/plots/` | Recall@k curves and review–product matching graphs |

**Time per stage.** 0: ~20 min · 1: ~75 min · 1b: ~3 min (CPU) · 1c: ~45 min · 2: ~85 min · 3: ~6 min.

**Randomness.** Seeds are fixed to 42 (`random`, `numpy`, `torch`, `torch.cuda`).
Validation is a fixed 10% of `train_gold.json` (2,000 instances).

## Pipeline

```
5 reviews + catalog (50,000 products)
   │
   ├─ Stage 0   BM25 ......................... baseline; its top-50 are the hard negatives of stage 1
   │
   ├─ Stage 1   shared encoder (MS MARCO BERT) one model for reviews and products
   │              phase 0: learn the catalog (a span of a product → the rest of it)
   │              phase 1: reviews → product, review ↔ review
   │
   ├─ Stage 1b  hybrid candidates ............ z(cosine) + 0.15·z(TF-IDF) → top-50 of 50,000
   ├─ Stage 1c  encoder round 2 .............. hard negatives from the hybrid top-50, then 1b again
   │
   ├─ Stage 2   cross-encoder (MiniLM-L12) ... re-ranks the top-50, listwise learning-to-rank
   │
   └─ Stage 3   review-based re-ranking
                  · review channel: products of the 3 most similar labeled instances go first
                  · review evidence: labeled candidates scored by their own five reviews
                  · predicted era: candidates without reviews scored by their estimated sale period
                  · one-to-one: a product claimed by several test queries is marked down
                                                                        └─► top-10
```

## Stage details

### Stage 0: BM25 (`src/bm25_stage.py`)

BM25 over the product text (title ×2, store, features, description; k1 = 1.2, b = 0.75).
It is the lexical baseline of the report.
Its top-50 per training instance also gives the hard negatives of stage 1.

### Stage 1: shared encoder (`src/shared_stage.py`)

One encoder, `sentence-transformers/msmarco-bert-base-dot-v5` with mean pooling, encodes both sides:

- reviews: prefix "query: ", 128 tokens each, the five vectors averaged;
- products: prefix "passage: ", title + store + features + description, 256 tokens.

**Phase 0, catalog (2 epochs).** An inverse cloze task on all 50,000 products.
A random 10–60-word span of a product's features and description is the query.
The rest of the same product (title, store, remaining text) is its positive, against the other 127 products of the batch.
This teaches the encoder the catalog before it sees any review.

**Phase 1, reviews (3 epochs).** Two tasks share the same weights:

- **reviews → product**: InfoNCE (τ = 0.05, 64 instances per batch), with in-batch negatives and one hard negative from the BM25 top-50;
- **review ↔ review**: the five reviews of an instance are split 2 + 3, and the two halves must find each other (symmetric InfoNCE). This uses train and test instances and needs no labels.

The stage saves the top-200 products per instance.

### Stage 1b: hybrid candidates (`src/hybrid_stage.py`, CPU)

Score = z(cosine) + μ·z(TF-IDF) over all 50,000 products, where z standardizes the scores of one query over the catalog.
The TF-IDF side compares the five reviews joined with the product text (title ×2, store, features, description; sublinear tf, English stop words).
μ = 0.15, chosen on validation by Recall@50, since the cross-encoder can only re-rank the top-50.

### Stage 1c: encoder round 2 (`src/shared_stage.py`, `src/hybrid_stage.py`)

Training continues from the stage-1 weights (no catalog phase): the same two tasks, 2 epochs, learning rate 1e-5.
The hard negative now comes from the hybrid top-50 minus the gold, the products the system actually confuses.
Stage 1b then runs again on the new embeddings.
Validation Recall@50 rose from 0.885 to 0.8955. After the cross-encoder, validation R@10 stayed flat (0.7165 → 0.7175),
while Kaggle rose at both later stages (+0.95%p re-ranked, +0.77%p final). Stages 2 and 3 use the round-2 encoder and its hybrid.

### Stage 2: cross-encoder (`src/rerank_stage.py`)

`cross-encoder/ms-marco-MiniLM-L12-v2` reads the reviews and a product together (512 tokens) and outputs one score.
It re-ranks the round-2 hybrid top-50.

- **Training:** listwise softmax loss over 1 gold + 7 negatives from the top-50, 2 epochs.
- **Input preprocessing** (`--review_share --doc_clean`): the five reviews share one 240-word budget, so short reviews leave room for long ones. The product text loses sales boilerplate and repeated phrases, and per-field budgets keep the description.
- **Final score** = z(cross-encoder) + w·z(hybrid score), with w = 1.5 chosen on validation.

### Stage 3: review-based re-ranking (`src/review_stage.py`)

**Why.** About half of the test products also appear in `train_gold.json` ("labeled products"), with five known reviews each.
For those products, their own reviews are the best evidence.
(First attempt: removing labeled products from the candidates raised validation R@10 from 0.63 to 0.72, but dropped Kaggle from 0.65 to 0.36.)

Stage 3 uses those reviews in two ways, then adds two steps for the rest:

1. **Review channel.** The products of the 3 labeled instances whose reviews are most similar to the query are placed first.
2. **Review evidence.** A candidate that is a labeled product gets score + λ·(z − c), where z is the standardized similarity between its five known reviews and the query reviews (λ = 1, c = 0).
3. **Predicted era.** A candidate without known reviews gets + η·z(−|query review year − predicted era|). The era of every product is predicted from its text by a ridge regression, fit on the review years of the labeled products (validation correlation 0.71).
4. **One-to-one.** Test queries hardly ever share a product: a test query's best match among the other test queries is no clearer than a match between two different labeled products. So each product answers at most one query. The list scores of all test queries become probabilities (softmax at temperature T). A product whose probabilities sum to more than 1 over all queries is marked down until they sum to 1 (Sinkhorn iterations with capped columns). Nothing is removed. In a local check without trained models on 20,000 queries, final R@10 rose from 0.566 to 0.599.

**Review similarity** (used by the channel and the evidence):

z(cosine) + μ·z(TF-IDF) + ν·z(time closeness) + ρ·z(helpful closeness)

- **cosine** of the mean review embeddings (round-2 encoder);
- **TF-IDF** of the reviews joined;
- **time closeness** = −log(1 + days between the median review times). A product is sold over a limited period, so its reviews are close in time: in the simulation, the right review set is a median 179 days away and the wrong top-10 sets 805 days;
- **helpful closeness** = −|difference of the mean log(1 + helpful votes)|. How often a product's reviews are voted helpful is a property of the product (correlation 0.86 between reviews 1–3 and 4–5 of the same product).

In the channel, time and helpful votes only re-rank the 50 review sets nearest by text.
Over all 20,000 sets, sets from the query's dates but about other products would win.
Star ratings and verified purchases were checked and add nothing.

**How the weights are chosen.** Validation products are never labeled products, so stage 3 is measured with a simulation.
Reviews 4–5 of each validation instance are the query.
Reviews 1–3 of half of the validation products are added as known reviews.

- μ, ν, ρ are chosen together by the channel's Recall@3: μ = 0.5, ν = 1, ρ = 1.5.
- η by the simulation's final Recall@10: η = 1.
- T by the likelihood of the gold under the softmax.
- λ = 1, c = 0 and 3 channel products were set on Kaggle. The simulation matches 2 reviews against 3 where test matches 5 against 5, so it undervalues the channel.

**Files written.** `..._k3_rr0.5_t1_h1.5.csv` (without the era), `..._h1.5_e1.csv` (with the era),
and `..._h1.5_e1_1to1.csv` (+ one-to-one, also saved as `<id>_final.csv`).

## Results

Validation Recall@10 is on the 2,000 held-out instances; Kaggle is the public leaderboard Recall@10.
Validation cannot measure stage 3 directly (validation products are never labeled), so those rows have Kaggle scores only.

### Main path

| Method | Val R@10 | Kaggle R@10 |
|---|---|---|
| BM25 (`bm25.csv`) ¹ | 0.3375 | 0.3721 |
| Dense retrieval, zero-shot MS MARCO BERT (`shared_msm_zs.csv`) | – | 0.2927 |
| Shared encoder, catalog phase + fine-tuned (`shared_msm.csv`) | 0.5895 | 0.6174 |
| + TF-IDF hybrid candidates (`hybrid_msm.csv`) | 0.6750 | 0.6920 |
| + encoder round 2 with hybrid hard negatives (`hybrid_msm_r2.csv`) | – | 0.7133 |
| + cross-encoder, listwise learning-to-rank (`rerank_hybrid_msm_r2_l12_prep.csv`) | 0.7175 | 0.7471 |
| + review channel and review evidence, cosine similarity (`..._ev_l1_c0_k3.csv`) | – | 0.7707 ² |
| + TF-IDF in the review similarity, μ = 0.25 (`..._k3_rr0.25.csv`) ³ | – | 0.7759 |
| + review time, ν = 0.5 (`..._k3_rr0.25_t0.5.csv`) ³ | – | 0.8004 |
| + helpful votes, μ = 0.5, ν = 1, ρ = 1.5 (`..._k3_rr0.5_t1_h1.5.csv`) ³ | – | 0.8145 |
| + predicted era of products without reviews, η = 1 (`..._h1.5_e1.csv`) ³ | – | 0.8215 |
| **+ one-to-one over the test queries (`..._h1.5_e1_1to1.csv` = `<id>_final.csv`, final)** | – | **0.8282** |

¹ From the first attempt, with the same BM25 settings; stage 0 measures it again.
² Another run of the same file scored 0.7710 (run-to-run difference 0.03%p).
³ Simulation results are in `outputs/results.json` (`Final simulation, ...`) and `outputs/review_channel/channel_sim.json`.
Channel Recall@3 with every validation product known: cosine 0.270 → + TF-IDF 0.321 → + time 0.4195 → + helpful votes 0.465.
Final Recall@10 with half of them known: 0.692 → 0.7025 → 0.7285 → 0.7425 → + predicted era 0.7525.
The time gain is all on known products (0.730 → 0.784; the others 0.675 → 0.673), close to its Kaggle gain (+2.45%p).

### Ablations

| Method | Val R@10 | Kaggle R@10 |
|---|---|---|
| Plain `bert-base-uncased`, no catalog phase, 4 epochs (`shared_bert.csv`) | – ⁴ | 0.5305 |
| Lexical TF-IDF alone (`src/lexical_stage.py`, no submission) | 0.5250 | – |
| Round 1 only, re-ranked (`rerank_hybrid_msm_l12_prep.csv`) | 0.7165 | 0.7376 |
| Round 1 only, + review channel and evidence | – | 0.7630 |
| Cross-encoder on the shared top-50, no hybrid (`rerank_msm_l12_prep.csv`) | 0.6905 | 0.7149 |
| Same, + review channel and evidence | – | 0.7498 |

⁴ In `outputs/results.json` of that run (`Shared encoder (bert)`).

### Tried and not used

Stage-3 steps that were built were submitted once and kept only if they beat the previous best on Kaggle.
Ideas that could be judged offline first had to pass a bar set before the run (+1%p held out, or the count given below).

| Idea | Result |
|---|---|
| Gate on the channel: a channel product goes first only if its similarity is ≥ τ = 9 (`..._k3_rr0.25_g9.csv`) | Kaggle 0.7702 vs 0.7759 |
| TF-IDF score added after the cross-encoder (`src/lexical_stage.py`, notebook section 2b) | Val 0.6905 → 0.6975; cross-fitted gain +0.6%p (95% interval −0.2 to +1.45). The same TF-IDF before the cross-encoder (stage 1b) gave +2.3%p re-ranked and +1.3%p final on Kaggle. |
| Telling known from unknown queries by their best review match (skip the channel, move labeled candidates) | +0.40%p ± 0.39 in the simulation. A known query whose best match is wrong looks like an unknown one (AUC 0.47). |
| Self-training the cross-encoder on confident test predictions | Only 1,847 predictions of unlabeled products at 85% simulated precision (3,000 required), so it was not trained. |

**First attempt (e5 encoder), no gain or within noise:**
- candidates and losses: BM25 + RRF candidates; pairwise / pointwise learning-to-rank losses; top-100 candidates; 15 negatives;
- extra training signals: category multi-task loss and category label propagation; self-training with pseudo-labels;
- review handling: review window and subset augmentation; per-review max aggregation;
- channel variants: front_k 2 / 4; candidate union with the review path (+55 min);
- other components: an MLP extractor on frozen embeddings (replaced by the cross-encoder); one-to-one assignment between test and labeled instances (dual softmax; not the one-to-one among test queries of stage 3);
- encoder variants: product-view and domain-adversarial tasks on the shared encoder (`--pp --adv`); separate review and product encoders (shared is 4× faster).

## Pretrained models

The honor code forbids models fine-tuned on Amazon product data. No external LLM API is used.

| Model | Training data (source) |
|---|---|
| `sentence-transformers/msmarco-bert-base-dot-v5` (110M parameters) | `bert-base-uncased` (BookCorpus + English Wikipedia; Devlin et al., 2019), then about 500K (query, passage) pairs of MS MARCO passage ranking (model card). |
| `cross-encoder/ms-marco-MiniLM-L12-v2` | MS MARCO passage ranking only (model card); base `microsoft/MiniLM-L12-H384-uncased`. |

Excluded:
- `intfloat/e5-*-v2`: its training data is not documented (the card only cites the v1 paper; course ruling);
- `sentence-transformers/all-*`: trained with Amazon reviews and AmazonQA;
- BGE: C-Pack uses Amazon review pairs.

## Repository layout

| Path | Content |
|---|---|
| `run.sh` | The whole pipeline in one script |
| `pipeline.ipynb` | The same steps as a notebook, with live training curves |
| `src/common.py` | Data loading, seeds, Recall@k, submission writer |
| `src/bm25_stage.py` | Stage 0 |
| `src/encoder.py`, `src/shared_losses.py` | Bi-encoder (mean pooling + L2), search, contrastive losses |
| `src/shared_stage.py` | Stages 1 and 1c |
| `src/hybrid_stage.py` | Stage 1b |
| `src/rerank_stage.py` | Stage 2 |
| `src/review_stage.py` | Stage 3 |
| `src/lexical_stage.py` | TF-IDF after the cross-encoder (tried, not used) |
| `src/visualize.py`, `src/analyze.py`, `src/plotting.py` | Recall curves, matching graphs, error analysis, live loss plots |
| `tests/` | Tests on tiny fake data with tiny random models (CPU, about 1 minute) |

All reviews are used, verified or not. Timestamps and helpful votes are used in stage 3 only; star ratings are not used.
