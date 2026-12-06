"""Hierarchy decoding, metrics, calibration, selective thresholds, OOD scores, uncertainty systems."""
import numpy as np
import pandas as pd
import pytest
from conftest import random_probs

from src.eval import metrics as M
from src.eval import ood as O
from src.eval import selective as S
from src.eval.evaluate import decisions, hierarchy_consistency
from src.eval.hierarchy import Hierarchy, constrained_marginals
from src.uncertainty import calibration as C
from src.uncertainty import systems as Y


def test_hierarchy_indexes(label_maps):
    h = Hierarchy(label_maps)
    assert len(h.pairs) == 3 and len(h.triples) == 4
    assert h.issue_mask.tolist() == [[True, True, False], [False, False, True]]
    assert h.pair_lookup[1, 0] == -1


def test_constrained_marginals_are_valid_distributions(label_maps, rng):
    h = Hierarchy(label_maps)
    probs = {"product": random_probs(rng, 50, 2), "issue": random_probs(rng, 50, 3), "subissue": random_probs(rng, 50, 3)}
    out = constrained_marginals(probs, h)
    for k in ("product", "issue", "subissue", "pair", "triple"):
        assert np.allclose(out[k].sum(1), 1.0, atol=1e-5), k
    assert np.allclose(out["issue"][:, 2], out["product"][:, 1], atol=1e-5)  # i3 only under B
    d = decisions(out, h)
    assert hierarchy_consistency(d["triple"], h)["valid_triple"] == 1.0


def test_ece_and_risk_coverage():
    y = np.array([0, 1, 1, 0])
    P = np.array([[1, 0], [0, 1], [0, 1], [1, 0]], float)
    assert M.ece(y, P) == pytest.approx(0.0)
    cov, risk = M.risk_coverage_curve(np.array([0.9, 0.8, 0.7, 0.6]), np.array([1, 1, 0, 1], bool))
    assert cov.tolist() == [0.25, 0.5, 0.75, 1.0]
    assert risk.tolist() == pytest.approx([0, 0, 1 / 3, 0.25])


def test_temperature_recovers_overconfidence(rng):
    n, c, T_true = 20000, 5, 2.5
    logits = rng.normal(0, 3, size=(n, c))
    p_true = np.exp(logits / T_true) / np.exp(logits / T_true).sum(1, keepdims=True)
    y = np.array([rng.choice(c, p=p) for p in p_true])
    P_over = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    T = C.fit_temperature(P_over, y)
    assert T == pytest.approx(T_true, rel=0.1)
    assert M.ece(y, C.scale(P_over, T)) < M.ece(y, P_over)
    assert (C.scale(P_over, T).argmax(1) == P_over.argmax(1)).all()


def test_threshold_meets_target_and_ucb_is_stricter(rng):
    conf = rng.uniform(size=5000)
    correct = rng.uniform(size=5000) < conf  # calibrated by construction
    tau_emp = S.choose_threshold(conf, correct, 0.05, "empirical")
    tau_ucb = S.choose_threshold(conf, correct, 0.05, "ucb")
    acc = conf >= tau_emp
    assert 1 - correct[acc].mean() <= 0.05
    assert tau_ucb >= tau_emp
    assert S.choose_threshold(conf, np.zeros(5000, bool), 0.05) == float("inf")


def test_per_product_policy(rng):
    n = 4000
    view = {"conf": rng.uniform(size=n), "pred_product": rng.integers(0, 2, n)}
    view["correct"] = rng.uniform(size=n) < np.where(view["pred_product"] == 0, view["conf"], view["conf"] ** 3)
    pol = S.fit_policy(view, "per_product", 0.05, 2, "empirical", 0.05, min_count=10, class_targets={1: 0.02})
    assert pol["per_product"][1] >= pol["per_product"][0]
    o = S.outcome(view, S.accept(view, pol), ["A", "B"])
    assert 0 <= o["coverage"] <= 1 and o["n_auto"] + o["n_review"] == n
    assert S.per_10k(o)["total"] == 10000


def test_mahalanobis_flags_shifted_data(rng):
    X = rng.normal(size=(2000, 8))
    y = rng.integers(0, 3, 2000)
    X[:, 0] += y * 3
    m = O.Mahalanobis(X, y, 3)
    s_in = m.score(rng.normal(size=(500, 8)) + np.eye(8)[0] * 3)["mahalanobis"]
    s_out = m.score(rng.normal(size=(500, 8)) + 6)["mahalanobis"]
    d = O.detection(s_in, s_out)
    assert d["auroc"] > 0.99 and d["fpr@95tpr"] < 0.05
    m2 = O.Mahalanobis.from_state(m.state())
    assert np.allclose(m2.score(X[:10])["mahalanobis"], m.score(X[:10])["mahalanobis"], rtol=1e-4)


def test_ensemble_uncertainty_decomposition(label_maps, rng):
    h = Hierarchy(label_maps)
    ids = np.arange(30)

    def member():
        return {"complaint_id": ids, "probs_product": random_probs(rng, 30, 2), "probs_issue": random_probs(rng, 30, 3),
                "probs_subissue": random_probs(rng, 30, 3)}
    probs, unc = Y.ensemble([member() for _ in range(4)], h)
    u = unc["pair"]
    assert np.all(u["epistemic"] >= 0) and np.allclose(u["total"], u["aleatoric"] + u["epistemic"], atol=1e-5)
    p1, u1 = Y.single(member(), h)
    assert np.all(u1["pair"]["epistemic"] == 0) and "pair" in p1
    with pytest.raises(ValueError):
        Y.ensemble([member(), {**member(), "complaint_id": ids[::-1]}], h)


def test_level_view_routing(label_maps, rng):
    h = Hierarchy(label_maps)
    probs = constrained_marginals({"product": random_probs(rng, 20, 2), "issue": random_probs(rng, 20, 3),
                                   "subissue": random_probs(rng, 20, 3)}, h)
    df = pd.DataFrame({"product_id": rng.integers(0, 2, 20), "issue_id": rng.integers(0, 3, 20)})
    v = S.level_view(probs, df, h, "routing")
    assert np.allclose(v["conf"], probs["pair"].max(1))
