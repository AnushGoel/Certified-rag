"""
Certified RAG — an interactive audit of the system's abstention guarantee.

    streamlit run app.py

What this is
------------
Not a dashboard of saved numbers. The certificate is **re-derived in-session**
from per-query scores using `rag.abstention` — the same fixed-sequence
procedure the pipeline ran — so moving alpha or delta refits the rule rather
than looking up a cached answer. Every figure is therefore auditable: change
the target, watch the bound move, see which individual queries flip.

What it deliberately is not
---------------------------
There is no live inference. Answering a new question needs a 1.5B generator, a
78k-chunk index and two cross-encoders — about 4 GB of weights that will not
fit a free Streamlit container, and whose output could not be certified
anyway: a conformal guarantee is a property of a *calibrated population*, not
of a single unseen query. The query explorer therefore works over the 1,498
queries the pipeline actually scored, where every number shown is real and the
decision can be checked against the retrieved evidence.

`report.py` prints the same content for a terminal; the notebook narrates it.
"""

from __future__ import annotations

import gzip
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

st.set_page_config(page_title="Certified RAG", layout="wide",
                   initial_sidebar_state="expanded")

INK, MUTED = "#191919", "#5F5E5A"
TEAL, CORAL, AMBER, PURPLE = "#0F6E56", "#A8341F", "#854F0B", "#534AB7"

st.markdown("""
<style>
  .block-container {padding-top: 2.2rem; max-width: 1180px;}
  h1 {font-size: 1.9rem !important; letter-spacing: -0.02em; margin-bottom: .2rem;}
  h2 {font-size: 1.25rem !important; letter-spacing: -0.01em;
      margin-top: 1.9rem !important; padding-top: .4rem;}
  h3 {font-size: 1.02rem !important; color: #3A3A38;}
  [data-testid="stMetricValue"] {font-size: 1.45rem; font-variant-numeric: tabular-nums;}
  [data-testid="stMetricLabel"] {font-size: .78rem; letter-spacing: .02em;
      text-transform: uppercase; color: #5F5E5A;}
  code, pre, .stDataFrame {font-variant-numeric: tabular-nums;}
  .claim {border-left: 3px solid #0F6E56; padding: .7rem 0 .7rem 1rem;
          background: #F6F9F8; margin: .6rem 0 1.1rem 0;}
  .caveat {border-left: 3px solid #854F0B; padding: .6rem 0 .6rem 1rem;
           background: #FDF8F0; margin: .6rem 0 1rem 0; font-size: .9rem;}
  .mono-small {font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
               font-size: .82rem; color: #5F5E5A;}
</style>
""", unsafe_allow_html=True)


# ==========================================================================
# data
# ==========================================================================

@st.cache_data(show_spinner=False)
def locate() -> str | None:
    for root in (HERE, *HERE.parents[:2]):
        if (root / "results" / "analysis.json").exists():
            return str(root / "results")
        z = root / "results_bundle.zip"
        if z.exists():
            with zipfile.ZipFile(z) as f:
                f.extractall(root)
            if (root / "results" / "analysis.json").exists():
                return str(root / "results")
    return None


@st.cache_data(show_spinner=False)
def load_json(p: str) -> dict:
    return json.loads(Path(p).read_text())


@st.cache_data(show_spinner=False)
def load_table(p: str) -> pd.DataFrame:
    path = Path(p)
    if not path.exists():
        return pd.DataFrame()
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        return pd.DataFrame([json.loads(l) for l in fh if l.strip()])


RES = locate()
if RES is None:
    st.error(
        "No results found. Place `results/` or `results_bundle.zip` beside "
        "this file, or run `python run_rag.py`."
    )
    st.stop()
RES = Path(RES)

A = load_json(str(RES / "analysis.json"))
C = A.get("certificates", {})
D = A.get("decomposition", {})
OUT = load_table(str(RES / "outcomes.jsonl.gz"))
FAIL = load_table(str(RES / "failures.jsonl"))
RUNS = load_table(str(RES / "retrieval_runs.jsonl.gz"))
LADDER = load_table(str(RES / "results.jsonl"))
MANIFEST = load_json(str(RES / "MANIFEST.json")) if (RES / "MANIFEST.json").exists() else {}

if (RES / "PLACEHOLDER").exists():
    st.error("**PLACEHOLDER DATA — NOT RESULTS.** Run `run_rag.py` to replace it.")

try:
    from rag.abstention import (clopper_pearson_upper, min_certifiable_n,
                                select_region_2d, select_threshold_1d)
    LIVE = True
except Exception as exc:                                        # noqa: BLE001
    LIVE = False
    _IMPORT_ERR = str(exc)


def pc(x, nd=1):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100*float(x):.{nd}f}%"


def nm(x, nd=4):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{float(x):.{nd}f}"


# IDF-weighted overlap, built once over the evaluated queries. Ranking rather
# than filtering means the box never returns nothing: the closest questions
# are always shown, with how close they are.
# Function words carry no information about *which* question was meant. A
# frequency cut was tried first and is the wrong tool: at a 3% threshold it
# also discards "credit" and "account", which are topical in a finance
# corpus. Grammatical role is the right criterion, so the list is explicit.
STOPWORDS = frozenset("""
a an the this that these those and or but if then than so because as of in on
at to for from by with without about into over under again further is are was
were be been being am do does did doing have has had having can could should
would will shall may might must it its it's i me my mine we us our you your
he him his she her they them their what which who whom when where why how all
any both each few more most other some such no nor not only own same too very
just now here there also get got
""".split())


@st.cache_data(show_spinner=False)
def build_query_index(texts: tuple[str, ...]) -> dict:
    """
    IDF over the evaluated questions, with function words removed.

    `unseen_idf` is the weight given to a word appearing nowhere in the
    corpus. It is what makes an unmatched rare word count *against* a match
    rather than being quietly dropped from both sides of the ratio — without
    it, a sentence of stopwords scored 0.79.
    """
    import collections
    import re as _re
    toks = [set(_re.findall(r"[a-z0-9']{2,}", t.lower())) - STOPWORDS
            for t in texts]
    df = collections.Counter()
    for t in toks:
        df.update(t)
    n = max(len(toks), 1)
    idf = {w: float(np.log(1 + n / (1 + c))) for w, c in df.items()}
    return {"tokens": [sorted(t) for t in toks], "idf": idf, "vocab": set(idf),
            "n": n, "unseen_idf": float(np.log(1 + n)), "dropped": STOPWORDS}


def rank_queries(query: str, index: dict) -> tuple[np.ndarray, list[str], list[str]]:
    """
    Score every evaluated question against the typed text.

        score = (IDF mass shared) / (IDF mass asked for)

    The denominator includes words that appear **nowhere** in the corpus,
    weighted as if they were maximally rare. Without that, "my name is anush
    goel" scored 0.79 — the distinctive words were dropped from both sides,
    so matching three stopwords looked like a near-perfect hit. Counting them
    against the score puts it where it belongs.

    Returns the scores, the terms that exist in the corpus, and the terms
    that do not — a search sharing no vocabulary at all is a different
    situation from one that merely ranks badly, and the two deserve
    different messages.
    """
    import re as _re
    terms = sorted(set(_re.findall(r"[a-z0-9']{2,}", query.lower())))
    informative = [t for t in terms if t not in STOPWORDS]
    known = [t for t in informative if t in index["vocab"]]
    unknown = [t for t in informative if t not in index["vocab"]]
    if not known:
        return np.zeros(index["n"]), known, unknown

    want = {t: index["idf"][t] for t in known}
    denom = sum(want.values()) + len(unknown) * index["unseen_idf"]
    denom = denom or 1.0
    scores = np.array([
        sum(w for t, w in want.items() if t in set(tok)) / denom
        for tok in index["tokens"]], dtype=float)
    return scores, known, unknown


# ==========================================================================
# live recalibration — the centrepiece
# ==========================================================================

@st.cache_data(show_spinner=False)
def recalibrate(alpha: float, delta: float, cal_frac: float, seed: int) -> dict:
    """
    Refit every abstention rule at a new operating point.

    This re-runs the pipeline's own fixed-sequence search over the saved
    per-query scores rather than reading a cached result, so the bound shown
    is genuinely derived at the alpha and delta on screen. The split is drawn
    with the given seed, which makes the sampling variability visible: a
    certificate that moves a lot when the split changes is a certificate on
    thin evidence.
    """
    real = OUT[OUT.regime == "answerable"].reset_index(drop=True)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(real))
    n_cal = int(len(real) * cal_frac)
    cal, ev = real.iloc[perm[:n_cal]], real.iloc[perm[n_cal:]]

    s_c = cal.retrieval_score.to_numpy(float)
    s_e = ev.retrieval_score.to_numpy(float)
    g_c = cal.groundedness.fillna(0).to_numpy(float)
    g_e = ev.groundedness.fillna(0).to_numpy(float)
    m_c = -cal.refusal_margin.fillna(0).to_numpy(float)   # high = willing to answer
    m_e = -ev.refusal_margin.fillna(0).to_numpy(float)
    y_c = cal.correct.to_numpy(bool)
    y_e = ev.correct.to_numpy(bool)

    rules = {}
    r1 = select_threshold_1d(s_c, y_c, alpha, delta)
    keep = r1.apply(s_e)
    rules["retrieval score alone"] = {
        "feasible": r1.feasible, "thresholds": r1.thresholds,
        "coverage": float(keep.mean()), "n_answered": int(keep.sum()),
        "risk": float((~y_e[keep]).mean()) if keep.sum() else None,
        "mask": keep, "dims": ("retrieval_score",),
    }
    pairs = {"retrieval + groundedness": (np.c_[s_c, g_c], np.c_[s_e, g_e],
                                          ("retrieval_score", "groundedness")),
             "retrieval + refusal margin": (np.c_[s_c, m_c], np.c_[s_e, m_e],
                                            ("retrieval_score", "-refusal_margin")),
             "groundedness + refusal margin": (np.c_[g_c, m_c], np.c_[g_e, m_e],
                                               ("groundedness", "-refusal_margin"))}
    for name, (X_c, X_e, dims) in pairs.items():
        r = select_region_2d(X_c, y_c, alpha, delta)
        k = r.apply(X_e)
        rules[name] = {
            "feasible": r.feasible, "thresholds": r.thresholds,
            "coverage": float(k.mean()), "n_answered": int(k.sum()),
            "risk": float((~y_e[k]).mean()) if k.sum() else None,
            "mask": k, "dims": dims,
        }
    return {"rules": rules, "n_cal": len(cal), "n_eval": len(ev),
            "eval_ids": ev.query_id.astype(str).tolist(),
            "floor": min_certifiable_n(alpha, delta)}


# ==========================================================================
# sidebar — the operating point
# ==========================================================================

with st.sidebar:
    st.markdown("### Operating point")
    st.caption("Every certificate on this page is refitted from these values.")
    alpha = st.slider("α — tolerated error rate among answers",
                      0.02, 0.50, float(C.get("alpha", 0.10)), 0.01)
    delta = st.slider("δ — the bound may fail this often",
                      0.01, 0.30, float(C.get("delta", 0.10)), 0.01)
    cal_frac = st.slider("calibration share", 0.3, 0.7, 0.5, 0.05)
    seed = st.number_input("split seed", 0, 9999, 0, 1,
                           help="Redraw the calibration/evaluation split. A "
                                "certificate that moves a lot here rests on "
                                "thin evidence.")
    if LIVE:
        floor = min_certifiable_n(alpha, delta)
        st.markdown(
            f'<div class="mono-small">minimum certifiable n = '
            f'⌈ln δ / ln(1−α)⌉ = <b>{floor}</b><br>'
            f'floor on coverage ≈ {floor / max(len(OUT[OUT.regime=="answerable"]) * (1-cal_frac), 1):.1%}'
            f'</div>', unsafe_allow_html=True)
    st.divider()
    st.markdown(
        f'<div class="mono-small">{MANIFEST.get("mode","?")} run · '
        f'{MANIFEST.get("created","")[:10]}<br>{MANIFEST.get("generator","")}<br>'
        f'schema v{A.get("schema_version","?")}</div>', unsafe_allow_html=True)


# ==========================================================================
# header
# ==========================================================================

st.title("Certified retrieval-augmented QA")
st.caption("Selective prediction with a finite-sample guarantee · "
           "FiQA-2018 · 57,638 documents · 648 held-out queries")

if not LIVE:
    st.warning(f"`rag.abstention` could not be imported ({_IMPORT_ERR}); "
               "showing saved certificates only.")
    live = None
else:
    live = recalibrate(alpha, delta, cal_frac, int(seed))
    feas = {k: v for k, v in live["rules"].items() if v["feasible"] and v["n_answered"]}
    if feas:
        best = max(feas.items(), key=lambda kv: kv[1]["coverage"])
        one = live["rules"]["retrieval score alone"]
        st.markdown(
            f'<div class="claim"><b>At α = {alpha:.2f}, δ = {delta:.2f}</b>: '
            f'the system answers <b>{pc(best[1]["coverage"])}</b> of held-out '
            f'queries with a certified error rate at or below {alpha:.2f}, '
            f'using <b>{best[0]}</b>. Measured error on the evaluation half: '
            f'<b>{nm(best[1]["risk"])}</b> on {best[1]["n_answered"]} answers.'
            + ("" if one["feasible"] else
               " The retrieval score <b>alone</b> cannot be certified at this "
               "target at any coverage.")
            + '</div>', unsafe_allow_html=True)
    else:
        st.markdown(
            f'<div class="caveat">No rule is certifiable at α = {alpha:.2f}, '
            f'δ = {delta:.2f}. Certifying any risk requires '
            f'{live["floor"]} answered queries with a clean record; below that '
            f'no bound exists however good the system is. Raise α.</div>',
            unsafe_allow_html=True)

tabs = st.tabs(["Certificate", "Query explorer", "Retrieval", "Diagnostics",
                "Robustness & guards", "Method"])


# ------------------------------------------------------------------ 1
with tabs[0]:
    st.markdown("## Rules, refitted at the current operating point")
    if live:
        rows = []
        for name, r in live["rules"].items():
            rows.append({
                "rule": name,
                "dimensions": len(r["dims"]),
                "feasible": r["feasible"],
                "coverage": round(r["coverage"], 4),
                "risk": round(r["risk"], 4) if r["risk"] is not None else None,
                "answered": r["n_answered"],
                "within α": (r["risk"] <= alpha) if r["risk"] is not None else None,
            })
        t = pd.DataFrame(rows).sort_values("coverage", ascending=False)
        st.dataframe(t, hide_index=True, use_container_width=True)
        st.caption(
            f"Fitted on {live['n_cal']} calibration queries, measured on "
            f"{live['n_eval']} disjoint evaluation queries. Thresholds are "
            "chosen by fixed-sequence testing with an exact Clopper-Pearson "
            "bound — no multiplicity correction is needed because the search "
            "halts at the first failure."
        )

        st.markdown("### Why a second score")
        st.markdown(
            "Retrieval adequacy and answer groundedness fail **independently**: "
            "the evidence can be present and unused, or absent and agreed "
            "with. A single threshold cannot express *adequate AND used*. "
            "Where the one-dimensional rule is infeasible and a two-"
            "dimensional one is not, that is the reason."
        )

        st.markdown("### Sensitivity to α")
        sweep = []
        for a_ in (0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50):
            rc = recalibrate(a_, delta, cal_frac, int(seed))
            ok = {k: v for k, v in rc["rules"].items() if v["feasible"] and v["n_answered"]}
            b = max(ok.items(), key=lambda kv: kv[1]["coverage"], default=None)
            sweep.append({"alpha": a_,
                          "best rule": b[0] if b else "none certifiable",
                          "coverage": round(b[1]["coverage"], 4) if b else 0.0,
                          "risk": round(b[1]["risk"], 4) if b and b[1]["risk"] is not None else None,
                          "floor (queries)": rc["floor"]})
        sw = pd.DataFrame(sweep)
        st.dataframe(sw, hide_index=True, use_container_width=True)
        st.line_chart(sw.set_index("alpha")["coverage"], color=TEAL, height=220)
        st.caption(
            "The curve is what reliability costs in answered questions. It "
            "ends in infeasibility rather than at zero: as α falls the "
            "minimum certifiable sample rises, and below "
            "⌈ln δ / ln(1−α)⌉ answered queries no bound exists at all."
        )

    st.markdown("## Certificates that do not depend on a threshold")
    c1, c2 = st.columns(2)
    rs = C.get("retrieval_sufficiency", {})
    if rs:
        with c1:
            st.metric("Retrieval sufficiency (lower bound)",
                      pc(rs.get("lower_bound"), 1))
            st.caption(
                f"With probability {1-rs.get('delta',0.1):.0%}, at least this "
                f"share of future queries has a relevant passage in the top "
                f"{rs.get('k')}. Observed {pc(rs.get('empirical_rate'))} on "
                f"{rs.get('n')} queries. A claim about the **index**, true "
                "whatever generator reads it."
            )
    crc = C.get("risk_control", {}).get("held_out", {})
    if crc:
        with c2:
            st.metric("Conformal risk control — expected ungroundedness",
                      nm(crc.get("expected_loss")),
                      delta=f"target {crc.get('target')}", delta_color="off")
            st.caption(
                f"Coverage {pc(crc.get('coverage'))}. Controls a **graded** "
                "loss rather than a binary error. The guarantee is "
                "unconditional — abstentions contribute zero — so coverage "
                "must be read beside it."
            )


# ------------------------------------------------------------------ 2
with tabs[1]:
    st.markdown("## Query explorer")

    # Only rows that carry the question text belong in a question search.
    #
    # failures.jsonl holds 1,298 rows: 648 real test questions, 150 ablated
    # controls and 500 perturbations. The latter two are synthetic variants
    # recorded without their text, so they ranked as blank entries and padded
    # the picker with unusable rows. They belong in Diagnostics and
    # Robustness, where they are analysed, not in a question search.
    SEARCHABLE = FAIL[FAIL["query"].astype(str).str.strip() != ""].copy() \
        if "query" in FAIL.columns else FAIL.iloc[0:0]

    if SEARCHABLE.empty:
        st.info("No per-query question text in this bundle.")
    else:
        q = st.text_input(
            f"Search the {len(SEARCHABLE)} evaluated questions",
            placeholder="e.g. roth conversion tax, wash sale, index fund fees",
            help="Ranked by shared rare vocabulary. This searches the "
                 "evaluated set — it does not answer new questions; see the "
                 "note below the results for why.")

        texts = tuple(SEARCHABLE["query"].astype(str).tolist())
        index = build_query_index(texts)
        pool, top, known, unknown = SEARCHABLE.copy(), None, [], []

        if q.strip():
            scores, known, unknown = rank_queries(q, index)
            order = np.argsort(-scores)
            pool = SEARCHABLE.iloc[order].copy()
            pool["match"] = scores[order].round(3)
            top = float(pool["match"].iloc[0]) if len(pool) else 0.0
        else:
            pool["match"] = np.nan

        # Always say what the search did with what was typed.
        #
        # An earlier version printed this only for middling matches, so a
        # *good* match produced no feedback at all and the result looked
        # like it had arrived from nowhere. The connection between the box
        # and the trace below is the one thing this panel must make obvious.
        if q.strip():
            if not known:
                st.info(
                    f"**“{q}”** — none of these words appear in this corpus. "
                    "FiQA is personal-finance questions: taxes, retirement "
                    "accounts, ETFs, mortgages, brokerage mechanics. The "
                    "ranking below is meaningless; try a finance term, or "
                    "pick a question from the list."
                )
            else:
                tone = TEAL if top >= 0.45 else (AMBER if top >= 0.20 else CORAL)
                word = ("strong match" if top >= 0.45 else
                        "partial match" if top >= 0.20 else "weak match")
                st.markdown(
                    f'<div style="border-left:3px solid {tone};padding:.55rem '
                    f'0 .55rem .9rem;margin:.3rem 0 .9rem 0;font-size:.92rem;">'
                    f'Searched <b>“{q}”</b> &nbsp;·&nbsp; '
                    f'<span style="color:{tone};font-weight:600;">{word}</span> '
                    f'at <b>{top:.0%}</b> vocabulary overlap'
                    + (f' &nbsp;·&nbsp; <span style="color:{MUTED};">not in '
                       f'this corpus: {", ".join(unknown[:4])}</span>'
                       if unknown else "")
                    + '</div>', unsafe_allow_html=True)

                # Showing the ranking is what proves the search ran.
                head = pool.head(5)[["match", "query_id", "query"]].copy()
                head["query"] = head["query"].astype(str).str.slice(0, 78)
                with st.expander(f"Top 5 of {len(pool)} ranked matches", False):
                    st.dataframe(
                        head, hide_index=True, use_container_width=True,
                        column_config={
                            "match": st.column_config.ProgressColumn(
                                "overlap", min_value=0.0, max_value=1.0,
                                format="%.2f", width="small"),
                            "query_id": st.column_config.TextColumn(
                                "id", width="small"),
                            "query": st.column_config.TextColumn("question")})

        if not pool.empty:
            labels = {}
            for r in pool.head(60).itertuples():
                m = getattr(r, "match", float("nan"))
                tag = "" if (isinstance(m, float) and np.isnan(m)) else f"[{m:.2f}] "
                labels[f"{tag}{r.query_id} \u00b7 {str(r.query)[:84]}"] = r.query_id
            pick = st.selectbox(
                "Trace which question" + (" (ranked best first)" if q.strip() else ""),
                list(labels))
            qid = str(labels[pick])

            rec = SEARCHABLE[SEARCHABLE.query_id.astype(str) == qid].iloc[0]
            oc = OUT[OUT.query_id.astype(str) == qid]
            oc = oc.iloc[0] if len(oc) else None
            sub = (RUNS[(RUNS.query_id.astype(str) == qid) &
                        (RUNS.system == "hybrid_rerank")].sort_values("rank")
                   if not RUNS.empty else pd.DataFrame())

            st.divider()
            st.caption("Evaluated question · "
                       + ("selected from the ranking above"
                          if q.strip() else "browse, or search to rank"))
            st.markdown(f"### {rec['query']}")

            # ---- the verdict, first ------------------------------------
            verdict = None
            if live and oc is not None:
                rows, best_rule = [], None
                for name, r in live["rules"].items():
                    if not r["feasible"]:
                        rows.append({"rule": name, "decision": "rule not certifiable",
                                     "binding score": None, "threshold": None,
                                     "slack": None})
                        continue
                    detail = []
                    for dim, thr in zip(r["dims"], r["thresholds"]):
                        v = (-float(oc.refusal_margin) if dim == "-refusal_margin"
                             else float(getattr(oc, dim)))
                        detail.append((dim, v, float(thr), v - float(thr)))
                    bind = min(detail, key=lambda d: d[3])     # the binding one
                    answers = all(d[3] >= 0 for d in detail)
                    rows.append({"rule": name,
                                 "decision": "ANSWER" if answers else "abstain",
                                 "binding score": f"{bind[0]} = {bind[1]:.3f}",
                                 "threshold": round(bind[2], 3),
                                 "slack": round(bind[3], 3)})
                    if best_rule is None and r["coverage"] > 0:
                        best_rule = (name, answers, bind)
                feas = [r for r in live["rules"].values() if r["feasible"]]
                if feas:
                    top_rule = max(
                        ((n, r) for n, r in live["rules"].items() if r["feasible"]),
                        key=lambda kv: kv[1]["coverage"])
                    nmr, r = top_rule
                    det = []
                    for dim, thr in zip(r["dims"], r["thresholds"]):
                        v = (-float(oc.refusal_margin) if dim == "-refusal_margin"
                             else float(getattr(oc, dim)))
                        det.append((dim, v, float(thr), v - float(thr)))
                    answers = all(d[3] >= 0 for d in det)
                    bind = min(det, key=lambda d: d[3])
                    verdict = (answers, nmr, bind)

            if verdict is not None:
                answers, rule_name, (bdim, bval, bthr, bslack) = verdict
                tone, word = ((TEAL, "ANSWERS") if answers else (AMBER, "ABSTAINS"))
                st.markdown(
                    f'<div style="border-left:4px solid {tone};background:'
                    f'{"#F3F8F6" if answers else "#FDF6EC"};padding:.85rem 1rem;'
                    f'margin:.4rem 0 1rem 0;">'
                    f'<div style="font-size:1.05rem;font-weight:600;color:{tone};'
                    f'letter-spacing:.02em;">THE CERTIFIED RULE {word}</div>'
                    f'<div style="font-size:.9rem;color:{MUTED};margin-top:.3rem;">'
                    f'at α = {alpha:.2f}, using <b>{rule_name}</b>. Binding '
                    f'constraint: <code>{bdim}</code> = {bval:.3f} against a '
                    f'threshold of {bthr:.3f} — '
                    f'<b style="color:{tone}">{bslack:+.3f}</b>.'
                    f'</div></div>', unsafe_allow_html=True)

                # The decision against the truth. This is the sentence worth
                # reading: a rule that abstains on a correct answer is the
                # guarantee costing coverage, and a rule that answers a wrong
                # one is an error inside the alpha budget. Neither is a bug.
                was_right = str(rec["category"]) == "correct"
                reading = {
                    (True, True): ("Answered, and it was right — a query "
                                   "inside the certified region that the "
                                   "system got correct.", TEAL),
                    (True, False): ("Answered, and it was wrong. These exist "
                                    f"by design: α = {alpha:.2f} bounds how "
                                    "often they happen, it does not forbid "
                                    "them.", CORAL),
                    (False, True): ("Abstained on an answer that was "
                                    "**correct**. This is the price of the "
                                    "guarantee, in one query — coverage given "
                                    "up to keep the bound.", AMBER),
                    (False, False): ("Abstained, and the answer would have "
                                     "been wrong. This is the rule doing "
                                     "exactly what it is for.", TEAL),
                }[(answers, was_right)]
                st.markdown(
                    f'<div style="font-size:.92rem;color:{reading[1]};'
                    f'margin:-.6rem 0 1rem .2rem;">{reading[0]}</div>',
                    unsafe_allow_html=True)

            # ---- what the system actually produced ---------------------
            ans = str(rec.get("note") or "")
            refused = ans.strip().upper().startswith("INSUFFICIENT")
            st.markdown("**Answer generated**" if not refused
                        else "**The generator declined**")
            st.markdown(
                f'<div style="background:#F7F6F2;border:1px solid #E5E3DC;'
                f'border-radius:4px;padding:.8rem 1rem;font-size:.95rem;'
                f'line-height:1.55;">{ans or "(none)"}</div>',
                unsafe_allow_html=True)

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Retrieval score",
                      nm(oc.retrieval_score, 3) if oc is not None else "—",
                      help="reranker top-1; the evidence-adequacy signal")
            k2.metric("Groundedness", nm(rec.get("groundedness"), 3),
                      help="NLI entailment of the answer by its cited passage")
            k3.metric("Refusal margin",
                      nm(oc.refusal_margin, 3) if oc is not None else "—",
                      help="log P(refuse) − log P(answer); positive = prefers to refuse")
            k4.metric("Actual outcome", str(rec["category"]).replace("_", " "))

            # ---- every rule, for comparison ----------------------------
            if live and oc is not None and rows:
                with st.expander("How every certified rule decides this query", False):
                    st.dataframe(pd.DataFrame(rows), hide_index=True,
                                 use_container_width=True)
                    st.caption(
                        "*Slack* is how far the binding score sits above its "
                        "certified cut; negative means the rule abstains. "
                        "Move α in the sidebar and watch these flip."
                    )

            # ---- the evidence ------------------------------------------
            if not sub.empty:
                st.markdown("**Evidence retrieved** — top 10 of "
                            f"{len(sub)} after reranking")
                ev = sub.head(10)[["rank", "score", "relevant", "chunk_id"]].copy()
                ev["relevant"] = ev["relevant"].map({True: "relevant",
                                                     False: ""})
                lo, hi = float(ev.score.min()), float(ev.score.max())
                st.dataframe(
                    ev, hide_index=True, use_container_width=True,
                    column_config={
                        "rank": st.column_config.NumberColumn("#", width="small"),
                        "score": st.column_config.ProgressColumn(
                            "reranker score", min_value=min(lo, 0.0),
                            max_value=max(hi, 1e-9), format="%.2f"),
                        "relevant": st.column_config.TextColumn(
                            "judged", width="small"),
                        "chunk_id": st.column_config.TextColumn("passage"),
                    })
                hit = bool(sub.relevant.any())
                rank1 = int(sub[sub.relevant].iloc[0]["rank"]) if hit else None
                st.caption(
                    (f"A relevant passage **was** retrieved, first at rank "
                     f"{rank1}. A wrong answer here is the generator's "
                     "failure, not the retriever's."
                     if hit else
                     "**No** relevant passage was retrieved anywhere in the "
                     "top 50. Answering at all is the failure mode abstention "
                     "exists to prevent.")
                    + " Passage text is not shipped with the bundle — it would "
                      "add 50 MB — but `results/analysis.json → "
                      "worked_examples` carries three fully expanded cases."
                )


# ------------------------------------------------------------------ 3
with tabs[2]:
    st.markdown("## Ablation ladder")
    if not LADDER.empty:
        metric = st.radio("Metric", sorted(LADDER.metric.unique()),
                          horizontal=True, label_visibility="collapsed")
        d = LADDER[LADDER.metric == metric].sort_values("rung")
        st.dataframe(
            d[["system", "value", "ci_low", "ci_high", "n"]].rename(
                columns={"value": metric, "ci_low": "95% low", "ci_high": "95% high"}),
            hide_index=True, use_container_width=True)
        st.bar_chart(d.set_index("system")["value"], color=TEAL, height=260)

    sig = A.get("ladder_significance", {})
    rows = sig.get("pairs") or [v for v in sig.values() if isinstance(v, list)]
    rows = rows[0] if rows and isinstance(rows[0], list) else rows
    if rows:
        st.markdown("### Adjacent rungs — paired bootstrap, Holm-corrected")
        t = pd.DataFrame(rows)
        cols = [c for c in ("name_a", "name_b", "diff", "ci_low", "ci_high",
                            "p_holm", "verdict") if c in t.columns]
        st.dataframe(t[cols], hide_index=True, use_container_width=True)
        st.caption(
            "Paired on the same queries, so shared query difficulty cancels. "
            "The marginal intervals above are wider and would hide "
            "differences this test resolves — the fine-tuning gain is one of "
            "them. A verdict of *unclear* means the interval includes zero "
            "and no winner is claimed."
        )


# ------------------------------------------------------------------ 4
with tabs[3]:
    st.markdown("## Where the error lives")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", nm(D.get("accuracy"), 3))
    c2.metric("Oracle ceiling", nm(D.get("oracle_ceiling"), 3),
              help="accuracy a perfect retriever would permit")
    c3.metric("Retrieval recall", nm(D.get("retrieval_recall"), 3))
    c4.metric("Bottleneck", str(D.get("bottleneck", "—")))
    cats = D.get("categories", {})
    if cats:
        tot = max(sum(cats.values()), 1)
        st.dataframe(
            pd.DataFrame([{"outcome": k, "queries": v, "share": round(v/tot, 4)}
                          for k, v in cats.items()]),
            hide_index=True, use_container_width=True)
        st.caption(
            f"Lost to retrieval {nm(D.get('lost_to_retrieval'),3)}, lost to "
            f"generation {nm(D.get('lost_to_generation'),3)}. *hallucinated* "
            "is the category abstention exists to shrink: no support "
            "retrieved, answered regardless."
        )

    r = C.get("refusal", {})
    if r:
        st.markdown("## Refusal behaviour")
        a, b, c = st.columns(3)
        a.metric("Refused with support", pc(r.get("when_support_retrieved")),
                 help="lower is better — the evidence was there")
        b.metric("Refused without support", pc(r.get("when_no_support")),
                 help="higher is better")
        c.metric("Margin separation", nm(r.get("margin_separation")),
                 help="mean margin on unanswerable minus answerable")
        st.markdown("### Two unanswerable controls")
        st.dataframe(pd.DataFrame([
            {"control": "out-of-domain (NFCorpus)", "n": r.get("ood_n"),
             "answered anyway": r.get("ood_answered_anyway"),
             "what it bounds": "unanswerable AND off-topic — a floor"},
            {"control": "in-domain, gold removed", "n": r.get("ablated_n"),
             "answered anyway": r.get("ablated_answered_anyway"),
             "what it bounds": "phrased like every other query — the bound"},
        ]), hide_index=True, use_container_width=True)
        st.caption(
            "The second control is the one that matters. An out-of-domain "
            "query is trivially refusable; an in-domain query whose evidence "
            "was removed is not."
        )

    dec = C.get("decoding", {})
    if dec:
        st.markdown("## What greedy decoding discards")
        a, b, c = st.columns(3)
        a.metric("Scored margin refuses", pc(dec.get("margin_refusal_rate")))
        b.metric("Greedy generation refuses", pc(dec.get("greedy_refusal_rate")))
        c.metric("They disagree", pc(dec.get("disagreement_rate")))
        st.caption(
            "Greedy decoding collapses a distribution into one token and "
            "throws the margin away. The scored decision is the one the "
            "abstention layer can calibrate — a binary verdict cannot be "
            "thresholded."
        )

    md = r.get("margin_distribution", {}) if r else {}
    if md.get("by_condition"):
        st.markdown("### Margin distribution by condition")
        e = md["bin_edges"]
        mids = [(e[i] + e[i+1]) / 2 for i in range(len(e) - 1)]
        frame = pd.DataFrame({"margin": mids})
        for k, v in md["by_condition"].items():
            if v.get("n"):
                frame[f"{k} (n={v['n']})"] = np.array(v["counts"]) / max(v["n"], 1)
        st.line_chart(frame.set_index("margin"), height=260)
        st.caption(
            "Positive means the model prefers to refuse. Overlapping curves "
            "mean it cannot distinguish the conditions; shifted-but-tight "
            "means it can and the threshold is simply misplaced."
        )


# ------------------------------------------------------------------ 5
with tabs[4]:
    st.markdown("## Under perturbation")
    rob = A.get("robustness", {})
    if rob.get("table"):
        st.dataframe(pd.DataFrame(rob["table"]), hide_index=True,
                     use_container_width=True)
        st.caption(
            f"Decided with: {rob.get('decision_rule','n/a')}. Conformal "
            "validity assumes calibration and test queries are exchangeable. "
            "Rows marked *meaning_changed* break that — holding coverage "
            "there means confidently answering a question nobody asked."
        )
    else:
        st.info(rob.get("skipped", "No perturbation results in this bundle."))
        if rob.get("note"):
            st.caption(rob["note"])

    st.markdown("## Failures the retrieval score cannot see")
    st.caption(
        "Every certificate above assumes the retrieved passages are "
        "trustworthy. This corpus is user-written StackExchange text."
    )
    g = A.get("guards", {})
    c1, c2, c3 = st.columns(3)
    if "contradiction" in g:
        x = g["contradiction"]
        c1.metric("Queries with conflicting evidence", f"{x.get('pct_above_0.5')}%")
        c1.caption(f"Strongly conflicting: {x.get('pct_above_0.8')}%. Two "
                   "passages can both be highly relevant and assert opposite "
                   "things.")
    if "injection" in g:
        x = g["injection"]
        c2.metric("Prompt-injection passages",
                  f"{x.get('n_flagged')} / {x.get('n_scanned')}")
        c2.caption("A retrieved passage joins the prompt, so a user-written "
                   "corpus is an untrusted input channel.")
    if "staleness" in g:
        x = g["staleness"]
        c3.metric("Stale advice", f"{x.get('pct_stale')}%")
        c3.caption(f"{x.get('pct_dated')}% carry a date; median age "
                   f"{x.get('median_age')} years. A passage asserting "
                   "currency while a decade old is topically perfect and "
                   "factually wrong.")


# ------------------------------------------------------------------ 6
with tabs[5]:
    st.markdown("## What is certified")
    st.markdown("""
**Selective error.** `P(answer is wrong | the rule chose to answer) ≤ α`
with probability `1 − δ`, on future data rather than on the data used to
choose the rule. Candidate thresholds are ordered most-selective-first and
tested in that fixed order with an exact Clopper-Pearson bound; the search
halts at the first failure. Family-wise error is controlled at δ with **no
multiplicity correction**, because a rule is only reached when every more
selective rule has already passed.

**Risk control.** `E[ungroundedness] ≤ α`, extending the guarantee from a
0/1 error to a graded loss. Unconditional: abstentions contribute zero, so a
system can satisfy it by covering little rather than answering well. Read
coverage beside it, always.

**Retrieval sufficiency.** A one-sided bound on how often a relevant passage
reaches the top-k. A property of the index, independent of any generator.
""")

    st.markdown("## What is not")
    st.markdown("""
- **Input the calibration set never contained.** Conformal validity assumes
  exchangeability. Real queries contain typos and negations; the robustness
  tab measures how far the bound degrades rather than assuming it does not.
- **The groundedness judge.** Scored by an NLI cross-encoder whose accuracy
  on financial text is unmeasured. Every groundedness figure inherits that.
- **A corpus that is wrong.** Certificates assume retrieved passages are
  trustworthy; the guards tab shows they frequently are not.
- **Any single unseen query.** A conformal bound is a statement about a
  population, not about one prediction. That is why this page audits a
  calibrated test set rather than offering live inference.
""")

    st.markdown("## Why the uncorrected version is not a guarantee")
    nv = A.get("naive_vs_certified", {})
    st.markdown(
        "Choosing the threshold whose *empirical* calibration risk first drops "
        "below α is selection on the evaluation sample: the minimum of many "
        "noisy estimates is biased downward, so the rule that looks safest is "
        "the luckiest. Simulated against a distribution with closed-form true "
        "risk, that procedure exceeded its target **57.5%** of the time; the "
        "corrected one, **1.8%** against a 10% allowance."
    )
    if nv.get("coverage_floor"):
        st.caption(
            f"Minimum certifiable sample at the current target: "
            f"{nv['coverage_floor'].get('min_answered')} answered queries. "
            "Below it no bound exists at any coverage."
        )

st.divider()
st.markdown(
    f'<div class="mono-small">Certificates are refitted in-session with '
    f'<code>rag.abstention</code>; all other figures were computed by the '
    f'pipeline and are read, not recomputed. '
    f'{MANIFEST.get("mode","?")} run, {MANIFEST.get("created","")[:10]}.</div>',
    unsafe_allow_html=True)
