"""The notebook's argument lists parse (no typos) and wire the final pipeline as intended.

BM25 + zero-shot -> shared encoder round 1 (MS MARCO BERT; catalog phase, then rp + rr with BM25 hard negatives)
-> its hybrid (cosine + TF-IDF) -> encoder round 2 from the round-1 weights with the hybrid top-50 as hard
negatives -> its hybrid -> cross-encoder trained on the round-2 hybrid top-50 -> review channel + evidence with
the round-2 encoder -> plots. No appendix (the dual-encoder path and the pp + adv ablation were removed) and no
gate (round 2 was adopted: Kaggle final 0.7630 -> 0.7707).
"""
import json
from pathlib import Path

from src import (analyze, bm25_stage, hybrid_stage, lexical_stage, rerank_stage, review_stage, shared_stage,
                 visualize)

MODS = (analyze, bm25_stage, hybrid_stage, lexical_stage, rerank_stage, review_stage, shared_stage, visualize)


def _cells():
    nb = json.load(open(Path(__file__).parents[1] / "pipeline.ipynb", encoding="utf-8"))
    return [("".join(c["source"]), c["cell_type"]) for c in nb["cells"]]


def _run(monkeypatch, cand=None, ce_cand=None):
    """Exec setup 3 (optionally with another CAND / CE_CAND), then every cell that calls a stage, with the
    stages' main() replaced by a recorder."""
    cells = _cells()
    setup = next(s for s, t in cells if t == "code" and s.startswith("# Setup 3"))
    parsed = []
    for mod in MODS:
        monkeypatch.setattr(mod, "main", lambda a, mod=mod: parsed.append((mod.__name__.split(".")[-1], a)))
    ns = {}
    code = "\n".join(l for l in setup.splitlines() if not l.startswith("%"))
    for name, value, line in (("CAND", cand, 'CAND = f"shared_{TAG}_r2" '),
                              ("CE_CAND", ce_cand, 'CE_CAND = f"hybrid_{TAG}_r2" ')):
        if value:
            assert line in code
            code = code.replace(line, f"{name} = {value!r} ")
    exec(code, ns)
    for s, t in cells:
        if t == "code" and ".main(" in s:
            exec(s, ns)
    return ns, parsed


def test_no_appendix_no_gate_and_no_removed_stages():
    text = "\n".join(s for s, _ in _cells())
    assert "## A." not in text and "## B." not in text
    assert "dual_stage" not in text and "review_ft_stage" not in text
    assert "hybrid_stage.gate" not in text and not hasattr(hybrid_stage, "gate")  # round 2 is the main path


def test_main_path_is_round_two(monkeypatch):
    from src.common import DEFAULT_ENCODER
    ns, parsed = _run(monkeypatch)
    assert ns["ENCODER"] == DEFAULT_ENCODER
    stages = [s for s, _ in parsed]
    shared = [a for s, a in parsed if s == "shared_stage"]
    zs = [a for a in shared if a.epochs == 0]
    assert len(zs) == 1 and zs[0].catalog_epochs == 0 and zs[0].model_name == DEFAULT_ENCODER  # pure zero-shot
    r1, r2 = [a for a in shared if a.epochs > 0]
    assert (r1.model_name, r1.epochs, r1.hard_neg_from, r1.tag) == (DEFAULT_ENCODER, 3, "bm25", "msm")
    assert r1.catalog_epochs == 2  # catalog phase (inverse cloze) before the review tasks
    assert r1.rr and not r1.pp and not r1.adv
    hyb1, hyb2 = [a for s, a in parsed if s == "hybrid_stage"]
    assert hyb1.cand_dir == f"shared_{r1.tag}" == ns["R1"] and hyb1.mu is None  # mu chosen on validation
    # Round 2 continues from round 1 and takes its hard negatives from the round-1 hybrid.
    assert r2.model_name.replace("\\", "/").endswith(f"{ns['R1']}/encoder")
    assert (r2.tag, r2.catalog_epochs, r2.epochs, r2.lr) == ("msm_r2", 0, 2, 1e-5)
    assert r2.hard_neg_from == "hybrid_msm" and r2.rr and r2.grad_ckpt
    assert hyb2.cand_dir == f"shared_{r2.tag}" == ns["CAND"]
    order = [i for i, (s, _) in enumerate(parsed) if s in ("shared_stage", "hybrid_stage")]
    assert [parsed[i][0] for i in order] == ["shared_stage", "shared_stage", "hybrid_stage",
                                             "shared_stage", "hybrid_stage"]  # zs, r1, hyb1, r2, hyb2
    assert stages.index("bm25_stage") < stages.index("shared_stage")
    assert order[-1] < stages.index("rerank_stage") < stages.index("review_stage")
    (ce,) = [a for s, a in parsed if s == "rerank_stage"]
    assert ce.cand_dir == "hybrid_msm_r2" == ns["CE_CAND"]  # cross-encoder on the round-2 hybrid
    assert ce.epochs == 2 and ce.review_share and ce.doc_clean and ce.tag == "hybrid_msm_r2_l12_prep"
    (rev,) = [a for s, a in parsed if s == "review_stage"]
    assert rev.model_dir.replace("\\", "/").endswith("shared_msm_r2/encoder") and rev.base == f"rerank_{ce.tag}"
    assert rev.suffix == "_hybrid_msm_r2_l12_prep"  # <id>_final_hybrid_msm_r2_l12_prep_ev_l1_c0_k3.csv
    assert rev.evidence and rev.front_k == "3" and rev.ev_lambdas == "1"
    for s in ("visualize", "analyze"):
        (a,) = [a for x, a in parsed if x == s]
        assert a.cand_dir == ns["CAND"] and a.final == rev.base
    (vis,) = [a for x, a in parsed if x == "visualize"]
    assert {"bm25", "shared_msm", "hybrid_msm", "hybrid_msm_r2"} <= set(vis.baselines.split(","))


def test_round_one_ablation_keeps_its_folders(monkeypatch):
    """CAND = R1, CE_CAND = hybrid_<TAG>: the round-1 pipeline (Kaggle 0.7630) in its own folders."""
    ns, parsed = _run(monkeypatch, cand="shared_msm", ce_cand="hybrid_msm")
    (ce,) = [a for s, a in parsed if s == "rerank_stage"]
    assert ce.cand_dir == "hybrid_msm" and ce.tag == "hybrid_msm_l12_prep"
    (rev,) = [a for s, a in parsed if s == "review_stage"]
    assert rev.model_dir.replace("\\", "/").endswith("shared_msm/encoder") and rev.base == "rerank_hybrid_msm_l12_prep"
    r2 = [a for s, a in parsed if s == "shared_stage" and a.epochs > 0][1]
    assert r2.tag == "msm_r2"  # section 1c never writes into the round-1 folder


def test_shared_only_ablation_gets_its_own_cross_encoder_folder(monkeypatch):
    """CE_CAND = CAND (no hybrid): the cross-encoder trains on the encoder's top-50 and writes its own folders."""
    ns, parsed = _run(monkeypatch, ce_cand="shared_msm_r2")
    (ce,) = [a for s, a in parsed if s == "rerank_stage"]
    assert ce.cand_dir == "shared_msm_r2" and ce.tag == "msm_r2_l12_prep"
    (rev,) = [a for s, a in parsed if s == "review_stage"]
    assert rev.base == "rerank_msm_r2_l12_prep" and rev.suffix == "_msm_r2_l12_prep"
