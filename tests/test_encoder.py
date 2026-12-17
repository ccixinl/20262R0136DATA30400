import pytest

from src import encoder, shared_stage
from src.common import Data, load_cands


def test_encoder_default_is_msmarco_bert():
    """e5-*-v2 is not allowed (training data undocumented). The shared encoder starts from the MS MARCO
    BERT-base retriever (bert-base-uncased + MS MARCO pairs, both documented, no Amazon data)."""
    from src.common import DEFAULT_ENCODER
    assert DEFAULT_ENCODER == "sentence-transformers/msmarco-bert-base-dot-v5"
    args = shared_stage.parse_args([])
    assert args.model_name == DEFAULT_ENCODER and args.hard_neg_from == "bm25"


def test_bm25_hard_negatives_are_bm25_top_k_without_gold(tiny_env):
    out = tiny_env["root"] / "outputs"  # conftest ran the BM25 stage here
    data = Data(str(tiny_env["data"]))
    args = shared_stage.parse_args(["--out_dir", str(out), "--hard_neg_topk", "5"])
    pool = encoder.hard_negative_pool(None, None, data, args, None)
    bm25 = load_cands(out / "bm25" / "cands_labeled.npz")[0]
    assert len(pool) == len(data.train_pos)
    for row, p in zip(pool, data.train_pos):
        g = data.labeled_gold[p]
        assert g not in row
        assert row == [int(j) for j in bm25[p, :5] if j != g]


def test_bm25_hard_negatives_need_the_bm25_stage(tiny_env, tmp_path):
    data = Data(str(tiny_env["data"]))
    args = shared_stage.parse_args(["--out_dir", str(tmp_path), "--hard_neg_topk", "5"])
    with pytest.raises(FileNotFoundError, match="bm25_stage"):
        encoder.hard_negative_pool(None, None, data, args, None)


def test_hard_negatives_from_another_candidate_folder(tiny_env, tmp_path):
    """Round 2: --hard_neg_from hybrid_<tag> reads that folder's cands_labeled.npz (top-k minus the gold)."""
    import numpy as np
    from src.common import save_cands
    data = Data(str(tiny_env["data"]))
    n_items = len(data.catalog)
    idx = np.array([[(i + j) % n_items for j in range(8)] for i in range(len(data.labeled))])
    save_cands(tmp_path / "hybrid_x" / "cands_labeled.npz", idx, np.zeros(idx.shape))
    args = shared_stage.parse_args(["--out_dir", str(tmp_path), "--hard_neg_topk", "5", "--hard_neg_from", "hybrid_x"])
    pool = encoder.hard_negative_pool(None, None, data, args, None)
    for row, p in zip(pool, data.train_pos):
        g = data.labeled_gold[p]
        assert row == [int(j) for j in idx[p, :5] if j != g]
