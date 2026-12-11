"""BM25 sparse vectors for keyword search.

Qdrant computes the IDF part itself (``Modifier.IDF`` on the sparse vector), so each document
vector only stores the saturated, length-normalised term frequency; a query vector is just the
set of its terms. Tokens are stemmed (Russian or English, picked per token by alphabet) so that
"отпуска" matches "отпуск" and "vacations" matches "vacation".
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

import snowballstemmer

_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
_CYRILLIC = re.compile(r"[а-яё]")

_STOPWORDS_EN = """
    a an and are as at be by for from has have how i in is it its of on or that the this to was what
    when where which who why will with you your do does did can
"""
_STOPWORDS_RU = """
    и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по только ее мне
    было вот от меня еще нет о из ему теперь когда даже ну вдруг ли если уже или ни быть был него до
    вас нибудь опять уж вам ведь там потом себя ничего ей может они тут где есть надо ней для мы
    тебя их чем была сам чтоб без будто чего раз тоже себе под будет ж тогда кто этот того потому
    этого какой совсем ним здесь этом один почти мой тем чтобы нее сейчас были куда зачем всех
    никогда можно при наконец два об другой хоть после над больше тот через эти нас про всего них
    какая много разве три эту моя впрочем хорошо свою этой перед иногда лучше чуть том нельзя такой
    им более всегда конечно всю между сколько
"""
STOPWORDS = frozenset(_STOPWORDS_EN.split() + _STOPWORDS_RU.split())


@lru_cache(maxsize=2)
def _stemmer(lang: str) -> snowballstemmer.stemmer:
    return snowballstemmer.stemmer(lang)


def tokenize(text: str) -> list[str]:
    tokens = []
    for raw in _TOKEN.findall(text.lower()):
        if raw in STOPWORDS or (len(raw) < 2 and not raw.isdigit()):
            continue
        lang = "russian" if _CYRILLIC.search(raw) else "english"
        tokens.append(_stemmer(lang).stemWord(raw))
    return tokens


def _term_index(term: str) -> int:
    return int.from_bytes(hashlib.blake2b(term.encode(), digest_size=4).digest(), "little")


@dataclass(frozen=True)
class SparseVector:
    indices: list[int]
    values: list[float]


class BM25Encoder:
    def __init__(self, k1: float = 1.2, b: float = 0.75, avg_doc_len: float = 120.0) -> None:
        self.k1, self.b, self.avg_doc_len = k1, b, avg_doc_len

    def encode_document(self, text: str) -> SparseVector:
        tokens = tokenize(text)
        tf = Counter(_term_index(t) for t in tokens)
        norm = self.k1 * (1 - self.b + self.b * len(tokens) / self.avg_doc_len)
        items = sorted(tf.items())
        return SparseVector(
            indices=[i for i, _ in items],
            values=[f * (self.k1 + 1) / (f + norm) for _, f in items],
        )

    def encode_query(self, text: str) -> SparseVector:
        indices = sorted({_term_index(t) for t in tokenize(text)})
        return SparseVector(indices=indices, values=[1.0] * len(indices))
