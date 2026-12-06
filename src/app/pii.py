"""Extra PII screening before a narrative is shown on screen (guide 8.6).

CFPB already redacts personal data as XXXX; this masks what may slip through (e-mail addresses,
phone numbers, SSN-like and long account-like digit runs, URLs). It only changes what is displayed;
the model always sees the original text, and nothing tries to reverse a redaction."""
from __future__ import annotations

import re

PATTERNS = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("URL", re.compile(r"\bhttps?://\S+|\bwww\.\S+", re.I)),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("PHONE", re.compile(r"(?<!\d)(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?!\d)")),
    ("NUMBER", re.compile(r"(?<!\d)\d(?:[\s-]?\d){7,}(?!\d)")),  # 8+ digits: card / account numbers
]


def mask(text: str) -> tuple[str, dict[str, int]]:
    """Text with PII-like spans replaced by [EMAIL], [PHONE], ... and the count per type."""
    counts: dict[str, int] = {}
    for name, rx in PATTERNS:
        text, n = rx.subn(f"[{name}]", text)
        if n:
            counts[name] = n
    return text, counts
