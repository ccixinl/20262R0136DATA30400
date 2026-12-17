#!/usr/bin/env bash
# Final pipeline (same steps as pipeline.ipynb, sections 0-4):
#   BM25 -> ONE shared encoder (MS MARCO BERT-base) for reviews and products: phase 0 learns the catalog
#   (inverse cloze), phase 1 reviews -> product + review <-> review with BM25 hard negatives
#   -> hybrid candidates: z(cosine) + mu * z(TF-IDF) over the whole catalog (CPU)
#   -> encoder round 2: continues from round 1 with the hybrid top-50 as hard negatives, then the hybrid again
#   -> MiniLM-L12 cross-encoder trained on the round-2 hybrid top-50 (preprocessed input)
#   -> review-to-review channel (front 3) + review evidence (lambda = 1, c = 0) with the round-2 encoder;
#      review matching = z(cosine) + mu * z(TF-IDF) + nu * z(review time) + rho * z(helpful votes);
#      candidates without reviews + eta * z(closeness to the era predicted from the product text);
#      mu, nu, rho, eta chosen on validation; one-to-one over the test queries (a product answers at most one query).
# Usage: bash run.sh   (STUDENT_ID defaults to 2024320005)
# Submission: outputs/submissions/<STUDENT_ID>_final.csv = <STUDENT_ID>_final_hybrid_msm_r2_l12_prep_ev_l1_c0_k3_rr0.5_t1_h1.5_e1_1to1.csv
#   (mu = 0.5, nu = 1, rho = 1.5, eta = 1 as chosen on validation; Kaggle 0.8282)
set -euo pipefail
cd "$(dirname "$0")"

DATA_DIR=${DATA_DIR:-project_release}
OUT_DIR=${OUT_DIR:-outputs}
STUDENT_ID=${STUDENT_ID:-2024320005}
# bert-base-uncased + ~500K MS MARCO pairs (documented, no Amazon data); e5-*-v2 may not be used
ENCODER=${ENCODER:-sentence-transformers/msmarco-bert-base-dot-v5}
TAG=${TAG:-msm}                         # outputs/shared_<TAG> (round 1), outputs/shared_<TAG>_r2 (round 2)
CATALOG_EPOCHS=${CATALOG_EPOCHS:-2}     # phase 0: inverse cloze on the 50,000 catalog products
EPOCHS=${EPOCHS:-3}                     # phase 1: review tasks
R2="${TAG}_r2"
RERANK=${RERANK:-hybrid_${R2}_l12_prep}  # cross-encoder run: outputs/rerank_<RERANK>
if [ -d /home/ec2-user/SageMaker ]; then
  export HF_HOME=${HF_HOME:-/home/ec2-user/SageMaker/hf}
fi
COMMON="--data_dir $DATA_DIR --out_dir $OUT_DIR"
CKPT=""
case "$ENCODER" in *base*|*large*) CKPT="--grad_ckpt" ;; esac  # fits the 24 GB GPU

pip install -q -r requirements.txt

# 0. BM25 (report baseline; its top-50 are the hard negatives of step 1) + zero-shot dense baseline
python -m src.bm25_stage   $COMMON --student_id "$STUDENT_ID"
python -m src.shared_stage $COMMON --model_name "$ENCODER" --tag "${TAG}_zs" --epochs 0 --student_id "$STUDENT_ID"
# 1. shared encoder: phase 0 catalog (a span of features + description finds the rest of its product),
#    phase 1 reviews -> product (InfoNCE, in-batch + BM25 hard negative) + review <-> review (2 + 3 split)
python -m src.shared_stage $COMMON --model_name "$ENCODER" --tag "$TAG" --catalog_epochs "$CATALOG_EPOCHS" \
                           --epochs "$EPOCHS" --rr --hard_neg_from bm25 $CKPT --student_id "$STUDENT_ID"
# 1b. hybrid candidates (CPU): shared-encoder cosine + TF-IDF, mu chosen on validation by R@50
python -m src.hybrid_stage $COMMON --cand_dir "shared_$TAG"
# 1c. encoder round 2: from the round-1 weights, hard negatives = hybrid top-50 minus the gold, 2 epochs, lr 1e-5;
#     then the hybrid again on the round-2 embeddings
python -m src.shared_stage $COMMON --model_name "$OUT_DIR/shared_$TAG/encoder" --tag "$R2" --epochs 2 --lr 1e-5 \
                           --rr --hard_neg_from "hybrid_$TAG" $CKPT --student_id "$STUDENT_ID"
python -m src.hybrid_stage $COMMON --cand_dir "shared_$R2"
# 2. cross-encoder trained on the round-2 hybrid top-50 (listwise, 1 gold + 7 negatives, 2 epochs, 512 tokens)
python -m src.rerank_stage $COMMON --cand_dir "hybrid_$R2" --tag "$RERANK" --grad_ckpt \
                           --group_size 8 --epochs 2 --cand_topn 50 --review_share --doc_clean \
                           --student_id "$STUDENT_ID"
# 3. review channel + review evidence (round-2 encoder; matching = cosine + TF-IDF + review time + helpful
#    votes) + predicted era for candidates without reviews -> submission files (without era, with era, + one-to-one = <id>_final.csv)
python -m src.review_stage $COMMON --model_dir "$OUT_DIR/shared_$R2/encoder" --base "rerank_$RERANK" \
                           --front_k 3 --suffix "_$RERANK" --student_id "$STUDENT_ID" \
                           --evidence --ev_front_k 3 --ev_c 0 --ev_lambdas 1
# 4. plots
python -m src.visualize    $COMMON --cand_dir "shared_$R2" --final "rerank_$RERANK" \
                           --baselines "bm25,shared_${TAG}_zs,shared_$TAG,hybrid_$TAG,hybrid_$R2"

echo "Submission: $OUT_DIR/submissions/${STUDENT_ID}_final.csv"
