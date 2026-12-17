import numpy as np
import torch

from src.review_stage import merged_sim

DIM = 64
U = np.eye(DIM, dtype=np.float32)[0]  # direction of the query reviews


def _at_cos(c, k):
    """Unit vector with cosine c to U, made unique by basis direction k (k >= 1)."""
    return (c * U + np.sqrt(1 - c * c) * np.eye(DIM, dtype=np.float32)[k]).astype(np.float32)


class _Data:
    labeled = [None] * 6
    labeled_gold = np.array([0, 1, 2, 15, 16, 19])

    def pos(self, split):
        return {"train": np.arange(5), "val": np.array([5])}[split]


def _toy():
    # 20 products: 0-14 close to the query (0.9), 15-18 far (0.2), the gold 19 orthogonal (0.0)
    prod = np.stack([_at_cos(0.9, 1 + i) for i in range(15)] + [_at_cos(0.2, 16 + i) for i in range(4)]
                    + [_at_cos(0.0, 20)])
    # labeled instances (5 reviews each): train 0-2 very close (0.99), train 3-4 far, val 5 = the query
    sets = [_at_cos(0.99, 30 + i) for i in range(3)] + [_at_cos(0.1, 33 + i) for i in range(2)]
    rows = [np.repeat(s[None], 5, 0) for s in sets]
    val_known = np.repeat(_at_cos(0.95, 40)[None], 3, 0)  # reviews 1-3: the gold's known reviews
    val_query = np.repeat(U[None], 2, 0)                 # reviews 4-5: the query
    lab_emb = np.vstack(rows + [val_known, val_query])
    lab_owner = np.repeat(np.arange(6), 5)
    return lab_emb, lab_owner, prod


def test_merged_sim_prefers_strong_review_match():
    lab_emb, lab_owner, prod = _toy()
    out = merged_sim(lab_emb, lab_owner, prod, _Data(), torch.device("cpu"), sim_known=1.0)
    assert set(out) == {"front3", "merged"}
    # front-3 puts three train products first, then 15 products beat the gold on product cosine -> miss;
    # one list scores the gold by its known reviews (0.95) -> 4th -> hit
    assert out["front3"] == 0.0
    assert out["merged"] == 1.0


def test_merged_sim_caps_k_at_index_size():
    lab_emb, lab_owner, prod = _toy()
    out = merged_sim(lab_emb, lab_owner, prod[:12], _Data(), torch.device("cpu"), sim_known=1.0,
                     k_prod=50, k_rev=50)
    assert 0.0 <= out["front3"] <= 1.0 and 0.0 <= out["merged"] <= 1.0


# ---------------------------------------------------------------- review matching: cosine + TF-IDF + time

import json  # noqa: E402

import scipy.sparse as sp  # noqa: E402

from src import review_stage, shared_stage  # noqa: E402
from src.common import Data, load_cands, save_cands  # noqa: E402

CPU = torch.device("cpu")


def _unit(x):
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def _meta(time, helpful=None):
    """Review-set meta rows: [median time in days, mean log1p(helpful votes)]."""
    time = np.asarray(time, dtype=float)
    return np.column_stack([time, np.zeros_like(time) if helpful is None else np.asarray(helpful, dtype=float)])


Q1 = np.array([[1.0, 0.0]], dtype=np.float32)
KNOWN4 = _unit(np.array([[1.0, 0.05], [0.9, 0.4], [0.0, 1.0], [-1.0, 0.0]]))  # cosine order 0, 1, 2, 3


def test_match_mu_zero_keeps_the_cosine_order():
    rng = np.random.RandomState(0)
    q, known = _unit(rng.randn(7, 16)), _unit(rng.randn(30, 16))
    res = review_stage.match(q, known, 5, CPU, chunk=3)
    idx, S = res[(0.0, 0.0, 0.0)]
    assert (idx == np.argsort(-(q @ known.T), 1)[:, :5]).all()
    assert (np.diff(S, axis=1) <= 0).all() and (S[:, 0] > 0).all()  # standard deviations, best first


def test_match_tfidf_can_overrule_the_cosine():
    qt = sp.csr_matrix(np.array([[0.0, 1.0]], dtype=np.float32))
    kt = sp.csr_matrix(np.array([[1, 0], [0, 1], [1, 0], [1, 0]], dtype=np.float32))  # words shared with set 1 only
    res = review_stage.match(Q1, KNOWN4, 2, CPU, (qt, kt, None, None), weights=((0, 0, 0), (2, 0, 0)))
    assert res[(0.0, 0.0, 0.0)][0][0, 0] == 0 and res[(2.0, 0.0, 0.0)][0][0, 0] == 1


def test_match_review_time_can_overrule_the_cosine():
    extra = (None, None, _meta([1000.0]), _meta([3000.0, 1010.0, 2500.0, np.nan]))  # set 1: the query's time
    res = review_stage.match(Q1, KNOWN4, 2, CPU, extra, weights=((0, 0, 0), (0, 3, 0)))
    assert res[(0.0, 0.0, 0.0)][0][0, 0] == 0 and res[(0.0, 3.0, 0.0)][0][0, 0] == 1
    assert np.isfinite(res[(0.0, 3.0, 0.0)][1]).all()


def test_match_helpful_can_overrule_the_cosine():
    extra = (None, None, _meta([1000.0], [2.0]), _meta([1000.0] * 4, [0.0, 2.0, 0.5, 0.1]))  # set 1: same level
    res = review_stage.match(Q1, KNOWN4, 2, CPU, extra, weights=((0, 0, 0), (0, 0, 3)))
    assert res[(0.0, 0.0, 0.0)][0][0, 0] == 0 and res[(0.0, 0.0, 3.0)][0][0, 0] == 1


def test_match_meta_missing_values_add_nothing():
    extra = (None, None, np.array([[np.nan, np.nan]]), _meta([1.0, 2.0, 3.0, 4.0], [0.0, 1.0, 2.0, 3.0]))
    res = review_stage.match(Q1, KNOWN4, 3, CPU, extra, weights=((0, 0, 0), (0, 3, 3)))
    assert (res[(0.0, 3.0, 3.0)][0] == res[(0.0, 0.0, 0.0)][0]).all() and np.isfinite(res[(0.0, 3.0, 3.0)][1]).all()


def test_review_time_only_re_ranks_the_text_nearest_sets():
    extra = (None, None, _meta([1000.0]), _meta([3000.0, 2900.0, 1000.0, 2500.0]))  # set 2: same time
    near = review_stage.match(Q1, KNOWN4, 2, CPU, extra, ((0, 9, 0),), time_k=2)[(0.0, 9.0, 0.0)][0]
    every = review_stage.match(Q1, KNOWN4, 2, CPU, extra, ((0, 9, 0),), time_k=4)[(0.0, 9.0, 0.0)][0]
    assert 2 not in near[0] and every[0, 0] == 2


def test_review_time_is_the_median_over_the_chosen_reviews():
    day = review_stage.DAY_MS
    qs = [{"reviews": [{"timestamp": d * day} for d in (10, 20, 30, 40, 1000)]}, {"reviews": [{"text": "x"}]}]
    assert review_stage.review_time(qs).tolist()[0] == 30
    assert review_stage.review_time(qs, (3, 4))[0] == 520 and np.isnan(review_stage.review_time(qs)[1])


def test_review_meta_is_time_and_mean_log_helpful():
    day, votes = review_stage.DAY_MS, (0, 1, 3, 7, 15)
    qs = [{"reviews": [{"timestamp": d * day, "helpful_vote": h} for d, h in zip((10, 20, 30, 40, 1000), votes)]},
          {"reviews": [{"text": "x"}]}]
    m = review_stage.review_meta(qs)
    assert m.shape == (2, 2) and m[0, 0] == 30 and np.isclose(m[0, 1], np.mean(np.log1p(votes)))
    m45 = review_stage.review_meta(qs, (3, 4))
    assert m45[0, 0] == 520 and np.isclose(m45[0, 1], np.mean(np.log1p([7, 15])))
    assert np.isnan(m[1]).all()


def test_evidence_mu_zero_is_the_cosine_and_tfidf_time_helpful_join():
    q = _unit(np.array([[1.0, 0.0], [0.0, 1.0]]))
    known = _unit(np.array([[1.0, 0.0], [0.6, 0.8], [0.0, 1.0]]))
    ranked = np.array([[0, 1, 5], [2, 1, -1]])
    item_row = np.array([0, 1, 2, -1, -1, -1])
    z0 = review_stage.evidence(q, ranked, known, item_row)
    cos = np.array([[1.0, 0.6, np.nan], [1.0, 0.8, np.nan]])
    assert np.allclose(z0, (cos - np.nanmean(cos)) / (np.nanstd(cos) + 1e-6), equal_nan=True)
    qt = sp.csr_matrix(np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32))  # TF-IDF disagrees with the cosine
    kt = sp.csr_matrix(np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], dtype=np.float32))
    z1 = review_stage.evidence(q, ranked, known, item_row, extra=(qt, kt, None, None), mu=5.0)
    assert np.isnan(z1[0, 2]) and np.isnan(z1[1, 2])  # no known reviews: no evidence
    assert z0[0, 0] > z0[0, 1] and z1[0, 0] < z1[0, 1]
    qm = _meta([100.0, 100.0], [2.0, 2.0])
    z2 = review_stage.evidence(q, ranked, known, item_row, extra=(None, None, qm, _meta([900.0, 100.0, np.nan])),
                               nu=5.0)  # set 1: same time; set 2: no time
    assert z2[0, 0] < z2[0, 1] and np.isfinite(z2[1, 0]) and np.isnan(z2[0, 2])
    z3 = review_stage.evidence(q, ranked, known, item_row,
                               extra=(None, None, qm, _meta([100.0] * 3, [0.0, 2.0, np.nan])), rho=5.0)
    assert z3[0, 0] < z3[0, 1] and np.isfinite(z3[1, 0])


def test_era_z_only_on_eligible_candidates():
    ranked = np.array([[0, 1, 2], [2, 3, -1]])
    era = np.array([2015.0, 2020.0, 2021.0, 2010.0])
    eligible = np.array([[True, True, False], [True, True, True]])
    z = review_stage.era_z(np.array([2020.0, 2010.0]), ranked, era, eligible)
    assert np.isnan(z[0, 2]) and np.isnan(z[1, 2])  # not eligible / empty slot
    assert z[0, 1] > z[0, 0] and z[1, 1] > z[1, 0] and np.isfinite(z[:, :2]).all()


def test_apply_evidence_adds_era_to_eligible_candidates():
    ranked, scores = np.array([[5, 6, 7]]), np.array([[3.0, 2.0, 1.0]])
    z = np.full((1, 3), np.nan)  # no known reviews
    era = np.array([[np.nan, -1.0, 2.0]])
    assert review_stage.apply_evidence(ranked, scores, z, 1.0, 0.0)[0].tolist() == [[5, 6, 7]]
    adj, _ = review_stage.apply_evidence(ranked, scores, z, 1.0, 0.0, era=era, eta=1.5)
    assert adj.tolist() == [[7, 5, 6]]  # 1 + 3 = 4 > 3 > 2 - 1.5


def test_product_era_follows_the_words_of_its_years():
    P = sp.csr_matrix(np.array([[1, 0], [1, 0], [0, 1], [0, 1], [1, 0], [0, 1]], dtype=np.float32))
    pred = review_stage.product_era(P, np.arange(4), np.array([2012.0, 2012.0, 2022.0, 2022.0]))
    assert pred.shape == (6,) and pred[4] < 2017 < pred[5]


def test_sim_split_queries_are_reviews_four_and_five():
    rng = np.random.RandomState(1)
    lab_emb = _unit(rng.randn(30, 8))
    lab_owner = np.repeat(np.arange(6), 5)

    class D(_Data):
        item_ids = list(range(20))

        def pos(self, split):
            return {"train": np.arange(4), "val": np.array([4, 5])}[split]

    sim = review_stage.sim_split(lab_emb, lab_owner, D(), 0.5)
    tail = review_stage.pool(lab_emb, lab_owner, 6, np.isin(np.arange(30) % 5, (3, 4)))
    head = review_stage.pool(lab_emb, lab_owner, 6, np.isin(np.arange(30) % 5, (0, 1, 2)))
    assert sim.is_known.sum() == 1 and len(sim.known_vec) == 5  # 4 train sets + reviews 1-3 of the known one
    assert np.allclose(sim.q, tail[4:])  # known and unknown queries alike
    assert np.allclose(sim.known_vec[4], head[4 + np.where(sim.is_known)[0][0]])
    assert np.isin(sim.known_item, sim.gold).sum() == 1  # the unknown product is not in the index


def test_one_to_one_gives_a_contested_product_to_its_best_query():
    # product 1 tops both queries; query 0 wants it far more, so it is marked down for query 1
    items = np.array([[1, 2, 3], [1, 4, 5]])
    scores = np.array([[6.0, 1.0, 0.0], [2.0, 1.9, 0.0]])
    adj, sc = review_stage.one_to_one(items, scores, 6, 1.0)
    assert adj[0, 0] == 1 and adj[1, 0] == 4
    assert sorted(adj[1]) == [1, 4, 5] and (np.diff(sc, axis=1) <= 0).all()  # nothing removed, best first
    # the loads end at most 1: no product is claimed by more than one query in total
    p = np.exp(sc - np.log(np.exp(sc).sum(1, keepdims=True)))
    assert np.bincount(adj.ravel(), p.ravel(), 6).max() < 1.01


def test_one_to_one_keeps_uncontested_lists_and_empty_slots():
    items = np.array([[1, 2, -1], [3, 4, 5]])
    scores = np.array([[2.0, 1.0, 0.0], [3.0, 2.0, 1.0]])
    adj, _ = review_stage.one_to_one(items, scores, 6, 1.0)
    assert adj.tolist() == [[1, 2, -1], [3, 4, 5]]


def test_fit_temperature_follows_the_score_scale():
    r = np.random.RandomState(0)
    s = r.randn(400, 10) * 2
    p = np.exp(s) / np.exp(s).sum(1, keepdims=True)  # true temperature 1
    gold = np.array([r.choice(10, p=row) for row in p])
    items = np.tile(np.arange(10), (400, 1))
    t1, t3 = (review_stage.fit_temperature(items, s * k, gold) for k in (1, 3))
    assert 0.7 < t1 < 1.4 and 2.2 < t3 < 4.2


def test_review_stage_writes_helpful_era_and_one_to_one_files(tiny_env):
    out = tiny_env["root"] / "outputs"
    common = ["--data_dir", str(tiny_env["data"]), "--out_dir", str(out)]
    shared_stage.main(shared_stage.parse_args(common + [
        "--model_name", str(tiny_env["encoder"]), "--tag", "t_rr", "--epochs", "0", "--topk", "20",
        "--encode_bs", "8"]))
    data = Data(str(tiny_env["data"]))
    idx, sc = load_cands(out / "shared_t_rr" / "cands_labeled.npz")
    save_cands(out / "rerank_t_rr" / "final_val.npz", idx[data.pos("val")], sc[data.pos("val")])
    save_cands(out / "rerank_t_rr" / "final_test.npz", *load_cands(out / "shared_t_rr" / "cands_test.npz"))
    args = common + ["--model_dir", str(out / "shared_t_rr" / "encoder"), "--base", "rerank_t_rr", "--evidence",
                     "--ev_front_k", "3", "--ev_lambdas", "1", "--ev_c", "0", "--topk", "10", "--lambdas", "0,1",
                     "--thresholds", "0", "--sim_front_ks", "0,3", "--encode_bs", "8",
                     "--rr_mu", "1", "--rr_nu", "2", "--rr_rho", "1"]
    review_stage.main(review_stage.parse_args(args + ["--suffix", "_t_rr", "--eta", "0.5"]))
    names = [f"studentID_final_t_rr_ev_l1_c0_k3_rr1_t2_h1{s}.csv" for s in ("", "_e0.5", "_e0.5_1to1")]
    assert sorted(p.name for p in (out / "submissions").glob("studentID_final_t_rr_*.csv")) == names
    for name in names:
        rows = (out / "submissions" / name).read_text(encoding="utf-8").splitlines()
        assert len(rows) == 1 + len(data.test) and all(len(set(r.split(",")[1:])) == 10 for r in rows[1:])
    final = (out / "submissions" / "studentID_final.csv").read_bytes()  # the required name: copy of the 1to1 file
    assert final == (out / "submissions" / names[2]).read_bytes()
    sim = json.load(open(out / "review_channel" / "channel_sim.json", encoding="utf-8"))
    assert (sim["mu"], sim["nu"], sim["rho"], sim["eta"]) == (1, 2, 1, 0.5)
    res = json.load(open(out / "results.json", encoding="utf-8"))
    assert any(k.startswith("Final simulation, TF-IDF + time + helpful review matching (mu=1, nu=2, rho=1, lambda=1")
               for k in res)
    assert any(k.startswith("Final simulation, + predicted product era (eta=0.5") for k in res)
    assert any(k.startswith("Final simulation, + one-to-one (T=") for k in res) and sim["one_to_one_T"] > 0
    review_stage.main(review_stage.parse_args(args + ["--suffix", "_t_rr0", "--eta", "0"]))  # eta 0: no era file
    assert sorted(p.name for p in (out / "submissions").glob("studentID_final_t_rr0_*.csv")) == [
        f"studentID_final_t_rr0_ev_l1_c0_k3_rr1_t2_h1{s}.csv" for s in ("", "_1to1")]
