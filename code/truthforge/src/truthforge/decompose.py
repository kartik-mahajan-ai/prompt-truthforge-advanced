"""P3: split a multi-part question into questions that can be answered alone.

Milestone 2 test T10 joined two questions into one and got an answer to only
the first: retrieval favoured one topic, so the second part was never
answered and never refused. Answering each part separately gives each its own
retrieval, its own verification and its own "not enough evidence".

The prompt text is kept in sync with prompts/final/P3_decomposer.txt.
"""

from __future__ import annotations

import re
from typing import Callable, Optional

DECOMPOSE_PROMPT = """You split a user's question into the separate questions it contains.

Rules:
- If the question asks about only one thing, write it back unchanged on one line.
- If it asks about two or more different things, write each one as a complete question that can be answered on its own.
- One question per line. No numbering, no bullets, no quotes, no other text.
- Keep the user's own words. Do not answer, explain or add anything.

Examples:
QUESTION: what is the capital of france and what language do they speak there
QUESTIONS:
what is the capital of france
what language do people speak in france

QUESTION: how do i reset my router
QUESTIONS:
how do i reset my router

QUESTION: {question}
QUESTIONS:"""

MAX_PARTS = 3
_LIST_MARK = re.compile(r"^\s*(?:[-*•]|\d+[.)]|QUESTION:?|Q\d*[:.)])\s*", re.I)
_WORD = re.compile(r"[a-z0-9]+")


_Q_START = {"what", "how", "why", "when", "where", "who", "whom", "which", "whose", "is", "are", "was",
            "were", "can", "could", "do", "does", "did", "should", "would", "will", "has", "have"}
_STOP = {"the", "and", "for", "with", "from", "that", "this", "what", "how", "why", "when", "where", "who",
         "which", "does", "are", "was", "were", "can", "could", "should", "would", "will", "has", "have",
         "also", "about", "into", "your", "you", "its", "their", "there", "they", "them", "between"}


def _words(s: str) -> set[str]:
    return set(_WORD.findall(s.lower()))


def _content(s: str) -> set[str]:
    """Content words, crudely singularised so "systems" matches "system"."""
    return {w[:-1] if len(w) > 3 and w.endswith("s") else w
            for w in _WORD.findall(s.lower()) if len(w) > 2 and w not in _STOP}


def _is_question(line: str) -> bool:
    first = (_WORD.findall(line.lower()) or [""])[0]
    return line.rstrip().endswith("?") or first in _Q_START


def _real_part(line: str, question: str) -> bool:
    """A part either reuses the user's words, or is a question about the
    user's topic (shares two content words). An answer ("X is caused by Y.")
    or an invented question shares too little and is rejected."""
    w = _words(line)
    if not w:
        return False
    if len(w & _words(question)) / len(w) >= 0.5:
        return True
    return _is_question(line) and len(_content(line) & _content(question)) >= 2


def parse_parts(raw: str, question: str) -> list[str]:
    """Turn the model's reply into a clean list of sub-questions.

    Guard against a small model's habits: list markers, blank lines, repeated
    lines, an answer instead of a question, or a "part" unrelated to what the
    user asked. Anything doubtful falls back to the original question, so
    decomposition can only ever add a retrieval, never lose the user's
    question. (Milestone 3 guard v2: v1 also rejected correct but reworded
    parts, e.g. test T10.)
    """
    parts: list[str] = []
    for line in (raw or "").splitlines():
        line = _LIST_MARK.sub("", line).strip().strip('"').strip()
        if not line or line.upper().startswith("QUESTIONS"):
            continue
        w = _words(line)
        if not _real_part(line, question):
            continue
        if any(_words(p) == w for p in parts):
            continue
        parts.append(line)
    if len(parts) < 2:
        return [question]
    return parts[:MAX_PARTS]


def decompose(question: str, generate_fn: Callable[..., str],
              max_new_tokens: Optional[int] = 64) -> tuple[list[str], str]:
    """Return (sub-questions, raw model output)."""
    prompt = DECOMPOSE_PROMPT.replace("{question}", question)
    try:
        raw = generate_fn(prompt, max_new_tokens=max_new_tokens)
    except TypeError:  # generators that take only a prompt
        raw = generate_fn(prompt)
    return parse_parts(raw, question), raw or ""
