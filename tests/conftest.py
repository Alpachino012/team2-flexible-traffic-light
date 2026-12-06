import numpy as np
import pytest


@pytest.fixture
def label_maps():
    """A small product -> issue -> sub-issue hierarchy: 2 products, 3 issues, 3 sub-issues."""
    return {
        "product": ["A", "B"], "issue": ["i1", "i2", "i3"], "subissue": ["s1", "s2", "__none__"],
        "none_label": "__none__", "other_label": "__other__",
        "hierarchy": {
            "product_issue": [["A", "i1", 10], ["A", "i2", 5], ["B", "i3", 7]],
            "product_issue_subissue": [["A", "i1", "s1", 6], ["A", "i1", "s2", 4], ["A", "i2", "__none__", 5],
                                       ["B", "i3", "s2", 7]],
        },
    }


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def random_probs(rng, n, c):
    p = rng.dirichlet(np.ones(c), size=n)
    return p.astype(np.float32)
