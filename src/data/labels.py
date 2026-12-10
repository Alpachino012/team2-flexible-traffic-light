"""Label spaces and the product -> issue -> sub-issue hierarchy.

All label spaces and hierarchy constraints are fitted on the TRAIN split only.
"""
from __future__ import annotations

from collections import Counter

import pandas as pd

# Old (pre 2017-04-24) product names -> new taxonomy names. Used only for the
# product-level long-horizon drift extension; issues/sub-issues do not map cleanly.
_OLD_TO_NEW_PRODUCT = {
    "Bank account or service": "Checking or savings account",
    "Credit card": "Credit card or prepaid card",
    "Prepaid card": "Credit card or prepaid card",
    "Credit reporting": "Credit reporting, credit repair services, or other personal consumer reports",
    "Money transfers": "Money transfer, virtual currency, or money service",
    "Virtual currency": "Money transfer, virtual currency, or money service",
    "Payday loan": "Payday loan, title loan, or personal loan",
    "Debt collection": "Debt collection",
    "Mortgage": "Mortgage",
    "Student loan": "Student loan",
}
_CONSUMER_LOAN_SUBPRODUCT = {
    "Vehicle loan": "Vehicle loan or lease",
    "Vehicle lease": "Vehicle loan or lease",
    "Installment loan": "Payday loan, title loan, or personal loan",
    "Title loan": "Payday loan, title loan, or personal loan",
    "Personal line of credit": "Payday loan, title loan, or personal loan",
    "Pawn loan": "Payday loan, title loan, or personal loan",
}


def harmonize_product(product: str, sub_product: str | None) -> str | None:
    """Map an old-taxonomy product to its new-taxonomy equivalent (None if no clean match)."""
    if product == "Consumer Loan":
        return _CONSUMER_LOAN_SUBPRODUCT.get(sub_product)
    if product == "Other financial service":
        return None  # grab-bag of unrelated services; excluded
    return _OLD_TO_NEW_PRODUCT.get(product, product)


def build_label_space(values: pd.Series, min_count: int = 1, other_label: str | None = None) -> list[str]:
    """Classes ordered by train frequency (desc, ties by name); rare ones merged into `other_label`."""
    counts = values.value_counts()
    keep = sorted(counts[counts >= min_count].index, key=lambda c: (-counts[c], c))
    if other_label is not None and (counts < min_count).any():
        keep.append(other_label)
    return keep


def apply_label_space(values: pd.Series, classes: list[str], other_label: str | None = None) -> pd.Series:
    known = set(classes)
    if other_label is not None and other_label in known:
        return values.where(values.isin(known), other_label)
    return values.where(values.isin(known))  # unknown -> NaN (should not happen for product)


def hierarchy_from_train(train: pd.DataFrame) -> dict:
    """Valid (product, issue) pairs and (product, issue, sub_issue) triples observed in train."""
    pairs = Counter(zip(train["product_label"], train["issue_label"]))
    triples = Counter(zip(train["product_label"], train["issue_label"], train["subissue_label"]))
    return {
        "product_issue": [[p, i, n] for (p, i), n in sorted(pairs.items())],
        "product_issue_subissue": [[p, i, s, n] for (p, i, s), n in sorted(triples.items())],
    }
