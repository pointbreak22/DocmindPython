"""Extractive 'LLM' with no network, used in tests and offline demos.

It does not write prose. It picks the sentences from the retrieved sources
that share the most words with the question and lists them with citations,
so the answer covers several sources instead of just the first one.
"""

from __future__ import annotations

import re
from collections.abc import AsyncIterator

from docmind.llm.base import ChatMessage

_SOURCE = re.compile(r'<source id="(\d+)"[^>]*>\s*(.*?)\s*</source>', re.DOTALL)
_WORD = re.compile(r"\w+", re.UNICODE)
_STOP = {
    "the", "and", "for", "with", "what", "which", "who", "how", "does", "did", "are", "was", "were",
    "this", "that", "from", "about", "have", "has", "can", "you", "your", "his", "her", "their",
    "как", "какие", "каких", "какой", "какими", "что", "чем", "где", "когда", "это", "для", "или",
    "при", "его", "она", "они", "был", "была", "были", "есть", "сколько", "можно", "нужно",
}  # fmt: skip
MAX_SENTENCES = 4


def _stems(text: str) -> set[str]:
    """Crude language-agnostic stemming: lowercase word prefixes (works for Russian and English)."""
    return {w[:5] for w in (m.lower() for m in _WORD.findall(text)) if len(w) >= 3 and w not in _STOP}


def _sentences(body: str) -> list[str]:
    text = " ".join(ln for ln in body.splitlines() if not ln.lstrip().startswith("#"))
    return [
        s.strip(" -•") for s in re.split(r"(?<=[.!?;])\s+|\s+[•·]\s+", " ".join(text.split())) if s.strip()
    ]


def extract_answer(prompt: str) -> str:
    sources = _SOURCE.findall(prompt)
    if not sources:
        return "I could not find the answer in the provided documents."
    question = prompt.rsplit("Question:", 1)[-1]
    q = _stems(question)

    scored: list[tuple[int, int, int, str]] = []  # (-score, source rank, position, sentence)
    for rank, (idx, body) in enumerate(sources):
        for pos, sentence in enumerate(_sentences(body)):
            overlap = len(q & _stems(sentence))
            if overlap:
                scored.append((-overlap, rank, pos, f"{sentence} [{idx}]"))

    if not scored:
        # No shared words (e.g. a Russian question about an English document): the sources are
        # already ranked by semantic search, so quote the opening of the best ones.
        picked = [f"{_sentences(body)[0]} [{idx}]" for idx, body in sources[:3] if _sentences(body)]
    else:
        seen: set[str] = set()
        picked = []
        for _, _, _, s in sorted(scored):
            key = s.rsplit(" [", 1)[0]
            if key not in seen:
                seen.add(key)
                picked.append(s)
            if len(picked) == MAX_SENTENCES:
                break
    if len(picked) == 1:
        return picked[0]
    return "\n".join(f"- {s}" for s in picked)


class FakeLLM:
    name = "fake:extractive"

    async def stream(self, system: str, messages: list[ChatMessage]) -> AsyncIterator[str]:
        answer = extract_answer(messages[-1]["content"])
        for i, piece in enumerate(answer.split(" ")):
            yield piece if i == 0 else " " + piece
