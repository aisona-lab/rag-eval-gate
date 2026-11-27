"""Deterministic text tokenization helpers for BM25, dense projection, and faithfulness."""

from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")

STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "of",
        "on",
        "or",
        "our",
        "should",
        "so",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "to",
        "use",
        "used",
        "using",
        "was",
        "we",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "you",
        "your",
    }
)


def tokenize(text: str) -> list[str]:
    """Tokenize text deterministically, preserving alphanumeric identifiers and splitting hyphens."""
    raw_tokens = _TOKEN_RE.findall(text.lower())
    tokens: list[str] = []
    for tok in raw_tokens:
        tokens.append(tok)
        if "-" in tok or "_" in tok:
            parts = [p for p in re.split(r"[-_]", tok) if p]
            if len(parts) > 1:
                tokens.extend(parts)
    return tokens


def content_tokens(text: str) -> list[str]:
    """Return non-stopword tokens suitable for overlap, routing, and faithfulness checks."""
    return [tok for tok in tokenize(text) if tok not in STOPWORDS and len(tok) > 1]


def bigrams(tokens: list[str]) -> list[str]:
    """Build adjacent space-joined bigrams from a token sequence."""
    if len(tokens) < 2:
        return []
    return [f"{tokens[i]} {tokens[i + 1]}" for i in range(len(tokens) - 1)]
