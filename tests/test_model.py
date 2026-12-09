"""The hierarchical model on a tiny randomly initialised BERT built from a config (no downloads)."""
import numpy as np
import pytest
import torch

transformers = pytest.importorskip("transformers")
from src.analysis.explain import integrated_gradients  # noqa: E402
from src.eval.hierarchy import Hierarchy  # noqa: E402
from src.models.model import ComplaintClassifier  # noqa: E402


@pytest.fixture
def encoder_dir(tmp_path):
    cfg = transformers.BertConfig(vocab_size=64, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                                  intermediate_size=64, max_position_embeddings=64)
    cfg.save_pretrained(tmp_path)
    return str(tmp_path)


def make(encoder_dir, label_maps, mode):
    torch.manual_seed(0)
    mcfg = {"name": "tiny", "encoder_config": encoder_dir, "mode": mode, "pooling": "mean", "head_hidden": 16,
            "dropout": 0.0}
    n = {t: len(label_maps[t]) for t in ("product", "issue", "subissue")}
    return ComplaintClassifier(mcfg, n, ["product", "issue", "subissue"], Hierarchy(label_maps)).eval()


def batch(b=6, L=12):
    g = torch.Generator().manual_seed(1)
    return torch.randint(5, 60, (b, L), generator=g), torch.ones(b, L, dtype=torch.long)


def test_hierarchical_joint_is_consistent(encoder_dir, label_maps):
    m = make(encoder_dir, label_maps, "hierarchical")
    ids, am = batch()
    with torch.no_grad():
        out = m(ids, am)
    pair, trip = out["joint_logp"]["pair"].exp(), out["joint_logp"]["triple"].exp()
    assert torch.allclose(pair.sum(1), torch.ones(len(ids)), atol=1e-5)
    assert torch.allclose(trip.sum(1), torch.ones(len(ids)), atol=1e-5)
    for t in ("product", "issue", "subissue"):
        assert torch.allclose(out["logp"][t].exp().sum(1), torch.ones(len(ids)), atol=1e-5)
    # invalid children get no mass: issue i3 is only valid under product B
    assert out["cond"]["issue"].exp()[:, 0, 2].max() < 1e-6


def test_teacher_forced_loss_is_joint_nll(encoder_dir, label_maps):
    m = make(encoder_dir, label_maps, "hierarchical")
    h = Hierarchy(label_maps)
    ids, am = batch()
    k = torch.arange(len(ids)) % len(h.triples)
    trip = torch.as_tensor(h.triples)[k]
    y = {"product": trip[:, 0], "issue": trip[:, 1], "subissue": trip[:, 2]}
    out = m(ids, am)
    lc = {"weights": {"product": 1.0, "issue": 1.0, "subissue": 1.0}}
    loss, _ = m.compute_loss(out, y, lc, {})
    joint = -out["joint_logp"]["triple"][torch.arange(len(ids)), k].mean()
    assert loss.item() == pytest.approx(joint.item(), rel=1e-5)


def test_flat_consistency_loss_and_energy(encoder_dir, label_maps):
    m = make(encoder_dir, label_maps, "flat")
    ids, am = batch()
    out = m(ids, am)
    y = {"product": torch.zeros(len(ids), dtype=torch.long), "issue": torch.zeros(len(ids), dtype=torch.long),
         "subissue": torch.zeros(len(ids), dtype=torch.long)}
    loss, parts = m.compute_loss(out, y, {"weights": {"product": .3, "issue": .5, "subissue": .2},
                                          "consistency_weight": 0.1}, {})
    assert torch.isfinite(loss) and parts["consistency"] >= 0
    assert set(out["lse"]) == {"product", "issue", "subissue"}


def test_integrated_gradients_completeness(encoder_dir, label_maps):
    m = make(encoder_dir, label_maps, "hierarchical")
    ids, _ = batch(1, 10)
    special = torch.zeros(10, dtype=torch.bool)
    special[[0, -1]] = True
    attr, delta = integrated_gradients(m, ids[0], special, 0, lambda o: o["joint_logp"]["pair"][:, 0], steps=64)
    assert attr.shape == (10,) and np.all(attr[[0, -1]] == 0)
    assert abs(delta) < 0.05  # sum of attributions ~ f(x) - f(baseline)
