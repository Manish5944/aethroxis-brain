"""
Aethroxis Brain - shared lexical tokenisation helpers.

Used by both the hashing embedder (content terms with light stemming) and the
SQLite FTS query builder (unstemmed keyword terms) so the two lexical
retrievers agree on which words carry meaning. Stopwords and single-letter
tokens are dropped; that is what stops questions like "What is the capital
of France?" from "matching" every document that contains the word "is".
"""
from __future__ import annotations

import re
from typing import List

# Unicode word characters (letters, digits, Devanagari letters + matras),
# without '_' and without Devanagari punctuation (danda ॥ । U+0964/0965) or
# Devanagari digits.
WORD_RE = re.compile(r"(?:[^\W_]|[\u0900-\u0963\u0971-\u097F])+", re.UNICODE)

STOPWORDS = frozenset("""
a an and are as at be been being but by can could did do does doing for from had has have having
he her here hers herself him himself his how i if in into is it its itself me more most my myself
no nor not of off on once only or other our ours ourselves out over own same she should so some
such than that the their theirs them themselves then there these they this those through to too
under until up very was we were what when where which while who whom why will with would you
your yours yourself yourselves about after before between during say says tell explain give
""".split()) | frozenset("""
के का की को में से पर और या है हैं था थी थे क्या कैसे कौन कब कहाँ क्यों कि यह वह ये वे एक लिए साथ
द्वारा तो भी नहीं कर करें करना हो होता होती होते अपने अपनी इस उस जो कोई कुछ सभी बाद ही
""".split())


def word_tokens(text: str) -> List[str]:
    """Lowercase content words: stopwords and 1-character tokens removed."""
    out: List[str] = []
    for raw in WORD_RE.findall(text.lower()):
        if len(raw) < 2 or raw in STOPWORDS:
            continue
        out.append(raw)
    return out


def stem(word: str) -> str:
    """Very light English suffix stripping (no external dependency)."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 5 and word.endswith("ing"):
        word = word[:-3]
    elif len(word) > 4 and word.endswith("ed"):
        word = word[:-2]
    elif len(word) > 4 and word.endswith("es"):
        word = word[:-2]
    elif len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        word = word[:-1]
    return word


def content_terms(text: str) -> List[str]:
    """Stopword-filtered, lightly stemmed terms used by the hashing embedder."""
    terms: List[str] = []
    for word in word_tokens(text):
        s = stem(word)
        if len(s) >= 2:
            terms.append(s)
    return terms
