"""Text normalisation for CFPB complaint narratives.

`clean_text` is applied identically at training and inference time (the reviewer
dashboard calls it too), so it is deliberately minimal: transformers do better on
near-raw text. It never tries to recover redacted content.
"""
from __future__ import annotations

import html
import re
import unicodedata

# {$75.00} -> $75.00   (CFPB wraps amounts in braces)
_MONEY = re.compile(r"\{\$([0-9][0-9,]*(?:\.[0-9]+)?)\}")
# XX/XX/XXXX, XX/XX/2017 -> XXXX   (dropping the year also removes a temporal shortcut)
_DATE_REDACT = re.compile(r"\bXX/XX/(?:X{2,4}|\d{2,4})\b")
# Runs of redaction tokens ("XXXX XXXX XXXX", "XXXX-XXXX") collapse to one token.
# CFPB narratives average ~12 redaction tokens each; collapsing saves sequence length.
_REDACT_RUN = re.compile(r"\bX{2,}\b(?:[\s,./-]*\bX{2,}\b)*")
# Redactions glued to a word ("RecoveryXXXXXXXX") get split off first.
_REDACT_ATTACHED = re.compile(r"(?<=[A-WYZa-z0-9])X{4,}")
_WS = re.compile(r"\s+")

REDACTION_TOKEN = "XXXX"


def clean_text(text: str) -> str:
    text = html.unescape(text)
    text = unicodedata.normalize("NFKC", text)
    text = _MONEY.sub(r"$\1", text)
    text = _DATE_REDACT.sub(REDACTION_TOKEN, text)
    text = _REDACT_ATTACHED.sub(" " + REDACTION_TOKEN, text)
    text = _REDACT_RUN.sub(REDACTION_TOKEN, text)
    return _WS.sub(" ", text).strip()


_KEY_X = re.compile(r"x{2,}")
_KEY_NONALNUM = re.compile(r"[^a-z0-9 ]+")


def dedup_key(text: str) -> str:
    """Aggressive normalisation used only to detect duplicates (never fed to a model)."""
    s = text.lower()
    s = _KEY_X.sub(" ", s)
    s = _KEY_NONALNUM.sub(" ", s)
    return _WS.sub(" ", s).strip()
