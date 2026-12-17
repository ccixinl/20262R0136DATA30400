import json

import numpy as np
import pytest

from src import hybrid_stage, rerank_stage, shared_stage
from src.common import Data, load_cands


def test_zrows_standardizes_each_row():
    s = np.array([[1.0, 2.0, 3.0], [10.0, 10.0, 40.0]], dtype=np.float32)
    z = hybrid_stage.zrows(s.copy())
    assert np.allclose(z.mean(1), 0, atol=1e-5) and np.allclose(z.std(1), 1, atol=1e-3)
    assert (np.argsort(-z, 1) == np.argsort(-s, 1)).all()  # monotone per row: mu = 0 keeps the cosine order


def test_gold_ranks_and_top_k():
    zc = np.array([[3.0, 2.0, 1.0], [0.0, 1.0, 2.0]], dtype=np.float32)
    zt = np.array([[0.0, 5.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32)
    r = hybrid_stage.gold_ranks(zc, zt, np.array([1, 2]), [0.0, 1.0])
    assert r[0.0].tolist() == [1, 0] and r[1.0].tolist() == [0, 0]
    assert r["tfidf"].tolist() == [0, 0]  # all-zero TF-IDF row: ties count in the gold's favor
    idx, sc = hybrid_stage.top_k(zc + zt, 2)
    assert idx.tolist() == [[1, 0], [2, 1]] and (np.diff(sc, axis=1) <= 0).all()


def _shared(env, tag):
    out = env["root"] / "outputs"
    shared_stage.main(shared_stage.parse_args([
        "--data_dir", str(env["data"]), "--out_dir", str(out), "--model_name", str(env["encoder"]),
        "--tag", tag, "--epochs", "0", "--topk", "20", "--encode_bs", "8"]))
    return out


def _hybrid(env, out, cand_dir, extra):
    hybrid_stage.main(hybrid_stage.parse_args([
        "--data_dir", str(env["data"]), "--out_dir", str(out), "--cand_dir", cand_dir,
        "--topk", "20", "--n_final", "10", "--chunk", "4"] + extra))


def test_hybrid_mu_zero_is_the_encoder_ranking(tiny_env):
    out = _shared(tiny_env, "t_hyb0")
    _hybrid(tiny_env, out, "shared_t_hyb0", ["--mu", "0", "--tag", "t_hyb0_mu0"])
    d = out / "hybrid_t_hyb0_mu0"
    idx, _ = load_cands(d / "cands_labeled.npz")
    q = np.load(out / "shared_t_hyb0" / "review_emb_labeled.npy").astype(np.float32)
    p = np.load(out / "shared_t_hyb0" / "product_emb.npy").astype(np.float32)
    assert (idx[:, 0] == (q @ p.T).argmax(1)).all()


def test_hybrid_stage_writes_shared_layout_for_the_cross_encoder(tiny_env):
    env = tiny_env
    out = _shared(env, "t_hyb")
    _hybrid(env, out, "shared_t_hyb", ["--mus", "0,0.5,2"])
    d = out / "hybrid_t_hyb"  # tag defaults to cand_dir without "shared_"
    data = Data(str(env["data"]))
    lab, _ = load_cands(d / "cands_labeled.npz")
    test, test_sc = load_cands(d / "cands_test.npz")
    assert lab.shape == (len(data.labeled), 20) and test.shape == (len(data.test), 20)
    assert (np.diff(test_sc, axis=1) <= 0).all()
    assert all(len(set(r)) == len(r) for r in lab)  # no duplicate products in a list
    assert load_cands(d / "final_val.npz")[0].shape == (len(data.pos("val")), 10)
    assert len((out / "submissions" / "hybrid_t_hyb.csv").read_text(encoding="utf-8").strip().splitlines()) == 11
    res = json.load(open(out / "results.json", encoding="utf-8"))
    key = next(k for k in res if k.startswith("Hybrid first stage (") and k.endswith("hybrid_t_hyb)"))
    assert {"R@1", "R@10", "R@50 gain (cross-fitted)"} <= set(res[key])  # R@50+ need lists longer than 20
    # The cross-encoder reads the hybrid folder like a shared_stage folder.
    rerank_stage.main(rerank_stage.parse_args([
        "--data_dir", str(env["data"]), "--out_dir", str(out), "--cand_dir", "hybrid_t_hyb",
        "--model_name", str(env["ce"]), "--epochs", "0", "--cand_topn", "10", "--tag", "t_hyb_ce",
        "--review_share", "--doc_clean", "--infer_bs", "16"]))
    assert (out / "rerank_t_hyb_ce" / "final_test.npz").exists()


def test_hybrid_stage_rejects_embeddings_of_other_data(tiny_env, tmp_path):
    src = tmp_path / "shared_bad"
    src.mkdir()
    np.save(src / "product_emb.npy", np.zeros((3, 4), dtype=np.float16))
    for s in ("labeled", "test"):
        np.save(src / f"review_emb_{s}.npy", np.zeros((3, 4), dtype=np.float16))
    with pytest.raises(ValueError, match="rerun shared_stage"):
        _hybrid(tiny_env, tmp_path, "shared_bad", ["--mu", "0"])


def test_round2_continues_from_round1_with_hybrid_negatives(tiny_env):
    """Section 1c end to end: round-1 encoder + its hybrid top-k as hard negatives -> round-2 encoder -> hybrid."""
    env = tiny_env
    out = _shared(env, "t_r1")
    _hybrid(env, out, "shared_t_r1", ["--mu", "0.5"])
    shared_stage.main(shared_stage.parse_args([
        "--data_dir", str(env["data"]), "--out_dir", str(out), "--model_name", str(out / "shared_t_r1" / "encoder"),
        "--tag", "t_r1_r2", "--epochs", "1", "--lr", "1e-5", "--rr", "--hard_neg_from", "hybrid_t_r1",
        "--batch_size", "4", "--test_batch", "2", "--hard_neg_topk", "5", "--topk", "20", "--encode_bs", "8",
        "--plot_every", "1000"]))
    log = (out / "shared_t_r1_r2" / "train_log.txt").read_text(encoding="utf-8")
    assert "epoch 1" in log and "catalog" not in log
    _hybrid(env, out, "shared_t_r1_r2", ["--mu", "0.5"])
    res = json.load(open(out / "results.json", encoding="utf-8"))
    assert res["Shared encoder (t_r1_r2)"]["tasks"] == "rp+rr"
    assert any(k.endswith(", hybrid_t_r1_r2)") for k in res)
