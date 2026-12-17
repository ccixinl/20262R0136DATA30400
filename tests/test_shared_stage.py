import json

import numpy as np

from src import shared_stage


def _run(env, tag, flags, epochs="1"):
    out = env["root"] / "outputs"
    args = ["--data_dir", str(env["data"]), "--out_dir", str(out), "--model_name", str(env["encoder"]),
            "--tag", tag, "--epochs", epochs, "--batch_size", "4", "--test_batch", "2", "--pp_batch", "4",
            "--hard_neg_topk", "5", "--topk", "20", "--encode_bs", "8", "--plot_every", "1000"] + flags
    shared_stage.main(shared_stage.parse_args(args))
    return out


def test_product_views():
    a, b = shared_stage.product_views({"title": "Red Mug", "store": "", "features": "", "description": ""})
    assert a.startswith("passage: ") and b.startswith("passage: ")
    assert "Store:" not in a
    assert b == a  # nothing but the title: view B falls back to the title view
    a, b = shared_stage.product_views({"title": "Red Mug", "store": "Acme", "features": "12 oz",
                                       "description": "ceramic"})
    assert a == "passage: Red Mug . Store: Acme"
    assert "Red Mug" not in b and "12 oz" in b and "ceramic" in b


def _item(n_feat=30, n_desc=30):
    return {"title": "Blue Kettle", "store": "Acme", "features": " ".join(f"f{i}" for i in range(n_feat)),
            "description": " ".join(f"d{i}" for i in range(n_desc))}


def test_catalog_pair_is_an_inverse_cloze_pair():
    """Pseudo-review = a random span of features + description; passage = the product without that span."""
    rng = np.random.RandomState(0)
    for _ in range(20):
        q, d = shared_stage.catalog_pair(_item(), rng, min_words=10, max_words=20)
        assert q.startswith("query: ") and d.startswith("passage: Blue Kettle . Store: Acme")
        span = q.removeprefix("query: ").split()
        assert 10 <= len(span) <= 20
        words = set(span) - {"."}  # "." joins features and description
        assert all(w.startswith(("f", "d")) for w in words)  # never the title or the store
        assert not words & set(d.split())  # the span is cut out of the passage
        body = " ".join(f"f{i}" for i in range(30)).split() + ["."] + [f"d{i}" for i in range(30)]
        i = body.index(span[0])
        assert body[i:i + len(span)] == span  # one contiguous span


def test_catalog_pair_short_body_and_determinism():
    q, d = shared_stage.catalog_pair(_item(3, 0), np.random.RandomState(0), min_words=10, max_words=20)
    assert q == "query: f0 f1 f2" and d == "passage: Blue Kettle . Store: Acme"  # whole body is the query
    a = shared_stage.catalog_pair(_item(), np.random.RandomState(7))
    b = shared_stage.catalog_pair(_item(), np.random.RandomState(7))
    assert a == b


def test_shared_stage_catalog_phase_runs_before_the_review_tasks(tiny_env):
    out = _run(tiny_env, "t_cat", ["--rr", "--catalog_epochs", "1", "--catalog_batch", "8"])
    log = (out / "shared_t_cat" / "train_log.txt").read_text(encoding="utf-8")
    assert "catalog epoch 1" in log and "after catalog phase" in log and "epoch 1 val" in log
    assert log.index("after catalog phase") < log.index("epoch 1 val")
    res = json.load(open(out / "results.json", encoding="utf-8"))
    assert "R@10" in res["Shared encoder (t_cat, after catalog phase)"]
    assert res["Shared encoder (t_cat)"]["tasks"] == "catalog -> rp+rr"
    assert (out / "shared_t_cat" / "catalog_loss.png").exists()


def test_shared_stage_without_catalog_phase_is_unchanged(tiny_env):
    out = _run(tiny_env, "t_nocat", ["--rr"])
    assert "catalog" not in (out / "shared_t_nocat" / "train_log.txt").read_text(encoding="utf-8")
    res = json.load(open(out / "results.json", encoding="utf-8"))
    assert res["Shared encoder (t_nocat)"]["tasks"] == "rp+rr"


def test_shared_stage_smoke_all_tasks(tiny_env):
    out = _run(tiny_env, "t", ["--rr", "--pp", "--adv"])
    d = out / "shared_t"
    idx = np.load(d / "cands_labeled.npz")["idx"]
    assert idx.shape == (30, 20)
    assert np.load(d / "final_val.npz")["idx"].shape[0] == 3
    assert np.load(d / "final_test.npz")["idx"].shape[0] == 10
    assert np.load(d / "product_emb.npy").shape == (40, 32)
    assert (d / "encoder" / "config.json").exists() and (d / "encoder" / "vocab.txt").exists()
    lines = (out / "submissions" / "shared_t.csv").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 11
    log = (d / "train_log.txt").read_text(encoding="utf-8")
    assert "epoch 1" in log and "adv_acc" in log and "pp" in log
    res = json.load(open(out / "results.json", encoding="utf-8"))
    for key in ("Shared encoder (t)", "Review-to-review channel (simulation, shared_t)",
                "One-list simulation (shared_t)"):
        assert key in res


def test_shared_stage_rr_only_has_no_adv(tiny_env):
    out = _run(tiny_env, "t_rr", ["--rr"])
    log = (out / "shared_t_rr" / "train_log.txt").read_text(encoding="utf-8")
    assert "epoch 1" in log and "rr" in log and "adv_acc" not in log


def test_shared_stage_rerun_truncates_log(tiny_env):
    out = _run(tiny_env, "t_again", ["--rr"])
    _run(tiny_env, "t_again", ["--rr"])
    log = (out / "shared_t_again" / "train_log.txt").read_text(encoding="utf-8")
    assert log.count("done in") == 1  # one run per log: the second run truncated the first


def test_shared_stage_zero_shot(tiny_env):
    out = _run(tiny_env, "t_zs", [], epochs="0")
    d = out / "shared_t_zs"
    assert (d / "final_test.npz").exists() and (d / "encoder" / "config.json").exists()
    assert "epoch 1" not in (d / "train_log.txt").read_text(encoding="utf-8")


def test_reuse_cross_encoder_and_channel(tiny_env):
    from src import rerank_stage, review_stage
    out = _run(tiny_env, "t_ce", ["--rr"])
    common = ["--data_dir", str(tiny_env["data"]), "--out_dir", str(out)]
    rerank_stage.main(rerank_stage.parse_args(common + [
        "--cand_dir", "shared_t_ce", "--model_name", str(tiny_env["ce"]), "--epochs", "0", "--cand_topn", "10",
        "--tag", "shared_t_ce_ce", "--review_share", "--doc_clean", "--infer_bs", "16"]))
    assert (out / "rerank_shared_t_ce_ce" / "final_test.npz").exists()
    review_stage.main(review_stage.parse_args(common + [
        "--model_dir", str(out / "shared_t_ce" / "encoder"), "--base", "rerank_shared_t_ce_ce", "--evidence",
        "--ev_front_k", "3", "--ev_lambdas", "1", "--ev_c", "0", "--suffix", "_shared_t_ce", "--topk", "10",
        "--lambdas", "0,1", "--thresholds", "0", "--sim_front_ks", "0,3", "--encode_bs", "8"]))
    (sub,) = (out / "submissions").glob("studentID_final_shared_t_ce_ev_l1_c0_k3*_1to1.csv")  # _rr<mu> if mu > 0
    assert len(sub.read_text(encoding="utf-8").strip().splitlines()) == 11


def test_shared_main_pipeline_smoke(tiny_env):
    """Main path: shared encoder -> cross-encoder TRAINED on the shared top-k -> channel + evidence -> plots."""
    from src import analyze, rerank_stage, review_stage, visualize
    out = _run(tiny_env, "t_main", ["--rr"])
    common = ["--data_dir", str(tiny_env["data"]), "--out_dir", str(out)]
    rerank_stage.main(rerank_stage.parse_args(common + [
        "--cand_dir", "shared_t_main", "--tag", "t_main_ce", "--model_name", str(tiny_env["ce"]), "--epochs", "1",
        "--group_size", "4", "--batch_queries", "4", "--cand_topn", "10", "--eval_every", "1000",
        "--eval_queries", "3", "--infer_bs", "16", "--plot_every", "1000", "--review_share", "--doc_clean"]))
    assert (out / "rerank_t_main_ce" / "model" / "config.json").exists()  # trained, not reused
    review_stage.main(review_stage.parse_args(common + [
        "--model_dir", str(out / "shared_t_main" / "encoder"), "--base", "rerank_t_main_ce", "--evidence",
        "--ev_front_k", "3", "--ev_lambdas", "1", "--ev_c", "0", "--suffix", "_t_main", "--topk", "10",
        "--lambdas", "0,1", "--thresholds", "0", "--sim_front_ks", "0,3", "--encode_bs", "8"]))
    (sub,) = (out / "submissions").glob("studentID_final_t_main_ev_l1_c0_k3*_1to1.csv")  # _rr<mu> if mu > 0
    assert len(sub.read_text(encoding="utf-8").strip().splitlines()) == 11
    visualize.main(visualize.parse_args(common + ["--cand_dir", "shared_t_main", "--final", "rerank_t_main_ce",
                                                  "--baselines", "bm25"]))
    assert (out / "plots" / "recall_at_k.png").exists()
    assert list((out / "plots").glob("matching_*.png"))
    analyze.main(analyze.parse_args(common + ["--cand_dir", "shared_t_main", "--final", "rerank_t_main_ce"]))
    assert (out / "analysis" / "analysis.json").exists()
