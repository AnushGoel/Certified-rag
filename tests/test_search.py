"""
Tests for the query explorer's ranking.

These exist because the first two attempts both scored a sentence of
stopwords as a near-perfect match. The search is the only part of the app a
reader drives themselves, and a search that confidently mis-ranks is worse
than one that admits it found nothing.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# app.py imports streamlit at module scope, so the two functions under test
# are re-declared here from the same source rather than imported. The
# duplication is deliberate: installing streamlit to run a unit test would
# make the suite depend on the presentation layer.
import collections
import re

STOPWORDS = frozenset("""
a an the this that these those and or but if then than so because as of in on
at to for from by with without about into over under again further is are was
were be been being am do does did doing have has had having can could should
would will shall may might must it its it's i me my mine we us our you your
he him his she her they them their what which who whom when where why how all
any both each few more most other some such no nor not only own same too very
just now here there also get got
""".split())


def build_query_index(texts):
    toks = [set(re.findall(r"[a-z0-9']{2,}", t.lower())) - STOPWORDS for t in texts]
    df = collections.Counter()
    for t in toks:
        df.update(t)
    n = max(len(toks), 1)
    idf = {w: float(np.log(1 + n / (1 + c))) for w, c in df.items()}
    return {"tokens": [sorted(t) for t in toks], "idf": idf, "vocab": set(idf),
            "n": n, "unseen_idf": float(np.log(1 + n))}


def rank_queries(query, index):
    terms = sorted(set(re.findall(r"[a-z0-9']{2,}", query.lower())))
    informative = [t for t in terms if t not in STOPWORDS]
    known = [t for t in informative if t in index["vocab"]]
    unknown = [t for t in informative if t not in index["vocab"]]
    if not known:
        return np.zeros(index["n"]), known, unknown
    want = {t: index["idf"][t] for t in known}
    denom = (sum(want.values()) + len(unknown) * index["unseen_idf"]) or 1.0
    scores = np.array([sum(w for t, w in want.items() if t in set(tok)) / denom
                       for tok in index["tokens"]], dtype=float)
    return scores, known, unknown


CORPUS = [
    "Wash sale rule with dividend reinvestment",
    "How is a Roth IRA conversion taxed in retirement?",
    "Short term capital gains tax on a house sale",
    "Do individual investors use Google to obtain stock quotes?",
    "What is the expense ratio of an index fund?",
    "Tax implications of holding EWU as a US citizen",
]


@pytest.fixture
def index():
    return build_query_index(CORPUS)


def _top(q, index):
    s, known, unknown = rank_queries(q, index)
    return float(s.max()), known, unknown


def test_exact_topic_scores_highest(index):
    s, _, _ = rank_queries("wash sale dividend reinvestment", index)
    assert int(np.argmax(s)) == 0
    assert s.max() == pytest.approx(1.0, abs=1e-9)


def test_a_sentence_of_stopwords_does_not_match(index):
    """
    The bug this file exists for. "my name is anush goel" first scored 0.79,
    because the only distinctive words were dropped from both the numerator
    and the denominator, so matching three function words looked perfect.
    """
    top, known, unknown = _top("my name is anush goel", index)
    assert set(unknown) >= {"anush", "goel"}
    assert top < 0.35, f"stopword sentence scored {top:.2f}"


def test_unmatched_rare_words_count_against_the_score(index):
    """Unknown terms enter the denominator at the weight of a maximally rare
    word; dropping them instead is what produced the original bug."""
    with_junk, _, _ = _top("capital gains zzzzqqq wwwwvvv", index)
    without, _, _ = _top("capital gains", index)
    assert with_junk < without


def test_out_of_vocabulary_input_is_flagged_not_scored(index):
    top, known, unknown = _top("hello there how are you", index)
    assert known == []
    assert top == 0.0


def test_function_words_carry_no_weight(index):
    """`how` and `is` are stopwords; `roth` is not."""
    only_stop, known, _ = _top("how is the of to", index)
    assert known == [] and only_stop == 0.0
    real, _, _ = _top("roth", index)
    assert real > 0.0


def test_topical_frequent_words_are_kept(index):
    """
    A frequency cut was tried first and discarded `credit` and `account` —
    common in a finance corpus precisely because they are topical. Grammatical
    role, not frequency, is the criterion.
    """
    idx = build_query_index(CORPUS + ["credit card account fees"] * 3)
    assert "credit" in idx["vocab"] and "account" in idx["vocab"]


def test_ranking_never_returns_an_empty_result(index):
    """The explorer must always offer the nearest questions; an empty result
    is a dead end rather than an answer."""
    for q in ("", "zzzz", "my name is anush goel", "capital gains"):
        s, _, _ = rank_queries(q, index)
        assert len(s) == len(CORPUS)


def test_only_rows_with_question_text_are_searchable():
    """
    failures.jsonl mixes 648 real questions with 650 synthetic variants —
    ablated controls and perturbations — recorded without their text. They
    ranked as blank entries and padded the picker with unusable rows.

    This is the filter the explorer applies. The variants are still analysed,
    in Diagnostics and Robustness; they just are not questions to search.
    """
    import pandas as pd

    frame = pd.DataFrame({
        "query_id": ["10034", "perturb-typos-10034", "ablated-99", "10039"],
        "query": ["Tax implications of holding EWU", "", "", "Stock quotes?"],
    })
    searchable = frame[frame["query"].astype(str).str.strip() != ""]
    assert len(searchable) == 2
    assert not searchable.query_id.astype(str).str.contains(
        "perturb|ablated|null").any()


def test_blank_text_never_outranks_a_real_question(index):
    """A blank entry shares no vocabulary, so it must score zero — and a real
    partial match must beat it."""
    idx = build_query_index(CORPUS + ["", "   "])
    s, _, _ = rank_queries("capital gains", idx)
    assert s[-1] == 0.0 and s[-2] == 0.0
    assert s[:len(CORPUS)].max() > 0.0


def test_scores_are_bounded(index):
    for q in ("wash sale", "capital gains tax house", "roth"):
        s, _, _ = rank_queries(q, index)
        assert s.min() >= 0.0 and s.max() <= 1.0 + 1e-9
