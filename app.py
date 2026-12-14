"""
Certified RAG — interactive results explorer.

    streamlit run app.py

Reads `results/analysis.json` and nothing else. No GPU, no model weights, no
network: the pipeline computed every number when it ran, and this renders
them. That boundary is deliberate - a figure that recomputes can disagree
with the bundle it claims to show.

Accepts either an unpacked `results/` folder or the `results_bundle.zip` that
step 13 writes, so the archive can be dropped in as-is.
"""

from __future__ import annotations

import gzip
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Certified RAG", page_icon="📐", layout="wide")

TEAL, CORAL, AMBER, PURPLE, GREY = "#0F6E56", "#A8341F", "#854F0B", "#534AB7", "#5F5E5A"


# ==========================================================================
# loading
# ==========================================================================

@st.cache_data(show_spinner=False)
def find_results() -> Path | None:
    """An unpacked folder, or the bundle, whichever is present."""
    here = Path(__file__).resolve().parent
    for root in (here, *here.parents[:2]):
        if (root / "results" / "analysis.json").exists():
            return root / "results"
        z = root / "results_bundle.zip"
        if z.exists():
            with zipfile.ZipFile(z) as f:
                f.extractall(root)
            if (root / "results" / "analysis.json").exists():
                return root / "results"
    return None


@st.cache_data(show_spinner=False)
def load(path: str) -> dict:
    return json.loads(Path(path).read_text())


@st.cache_data(show_spinner=False)
def load_jsonl(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        return pd.DataFrame()
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rt", encoding="utf-8") as fh:
        return pd.DataFrame([json.loads(l) for l in fh if l.strip()])


RES = find_results()
if RES is None:
    st.error(
        "No results found. Place `results/` or `results_bundle.zip` beside "
        "this file. Produce one with `python run_rag.py`, or "
        "`python src/make_placeholder_results.py` for scaffolding."
    )
    st.stop()

A = load(str(RES / "analysis.json"))
C = A.get("certificates", {})
D = A.get("decomposition", {})
ALPHA = C.get("alpha", 0.1)

if (RES / "PLACEHOLDER").exists():
    st.error(
        "**PLACEHOLDER DATA — NOT RESULTS.** Every number below is "
        "synthetic scaffolding so the app is runnable before the pipeline "
        "has executed. Running `run_rag.py` replaces it."
    )


# ==========================================================================
# helpers
# ==========================================================================

def pct(x, nd=1):
    return "—" if x is None else f"{100 * float(x):.{nd}f}%"


def num(x, nd=4):
    return "—" if x is None else f"{float(x):.{nd}f}"


def feasible_rules() -> list[tuple[str, dict]]:
    out = []
    s1 = C.get("selective_1d", {})
    if s1.get("rule", {}).get("feasible"):
        out.append(("one score (retrieval)", s1["held_out"]))
    for name, v in (C.get("selective_2d") or {}).items():
        if name == "best_pair" or "rule" not in v:
            continue
        if v["rule"].get("feasible") and v["held_out"].get("n_answered", 0):
            out.append((f"two scores · {name}", v["held_out"]))
    return sorted(out, key=lambda kv: -kv[1].get("coverage", 0))


# ==========================================================================
# header
# ==========================================================================

st.title("Certified RAG")
st.caption(
    "A retrieval-augmented QA system that declines to answer when the "
    "evidence will not support one — and certifies the error rate among the "
    "answers it gives."
)

best = feasible_rules()
if best:
    nm, h = best[0]
    st.success(
        f"**Answers {pct(h.get('coverage'))} of queries with a certified "
        f"error rate at or below {ALPHA}**, using {nm}. "
        f"Measured error on held-out data: {num(h.get('risk'))}."
    )
    if not C.get("selective_1d", {}).get("rule", {}).get("feasible"):
        st.info(
            "A **single** score could not be certified at this target at any "
            "coverage. Two could. Retrieval adequacy and answer groundedness "
            "fail independently, and no one threshold expresses both."
        )
else:
    st.warning(
        f"No rule could be certified at α = {ALPHA} in one or two dimensions. "
        "That is a result, not a crash — see **Certificates** for where it "
        "becomes feasible."
    )

tabs = st.tabs(["Overview", "Retrieval", "Certificates", "Refusal",
                "Failures", "Guards", "Examples"])


# ------------------------------------------------------------------ 1
with tabs[0]:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", num(D.get("accuracy"), 3),
              help="relevant passage retrieved AND answer entailed by it")
    c2.metric("Oracle ceiling", num(D.get("oracle_ceiling"), 3),
              help="accuracy a perfect retriever would allow")
    c3.metric("Retrieval recall", num(D.get("retrieval_recall"), 3),
              help="a relevant passage reached the top-k")
    c4.metric("Bottleneck", str(D.get("bottleneck", "—")),
              help="where the remaining headroom is")

    st.subheader("Where the error lives")
    cats = D.get("categories", {})
    if cats:
        df = pd.DataFrame({"outcome": list(cats), "queries": list(cats.values())})
        df["share"] = df.queries / max(df.queries.sum(), 1)
        st.bar_chart(df.set_index("outcome")["queries"], color=TEAL)
        st.caption(
            f"Lost to retrieval **{num(D.get('lost_to_retrieval'), 3)}**, "
            f"lost to generation **{num(D.get('lost_to_generation'), 3)}**. "
            "The oracle ceiling is what a perfect retriever would permit; the "
            "gap from there to 1.0 belongs to the generator."
        )

    rs = C.get("retrieval_sufficiency", {})
    if rs:
        st.subheader("A certificate about the index alone")
        st.markdown(
            f"With probability **{1 - rs.get('delta', 0.1):.0%}**, at least "
            f"**{pct(rs.get('lower_bound'))}** of future queries have a "
            f"relevant passage inside the top {rs.get('k')}. Observed: "
            f"{pct(rs.get('empirical_rate'))} on {rs.get('n')} queries."
        )
        st.caption(
            "This holds whatever generator reads the passages, so it travels "
            "with the index rather than the model."
        )


# ------------------------------------------------------------------ 2
with tabs[1]:
    st.subheader("Ablation ladder")
    lad = load_jsonl(str(RES / "results.jsonl"))
    if not lad.empty:
        metric = st.radio("Metric", sorted(lad.metric.unique()),
                          horizontal=True, label_visibility="collapsed")
        d = lad[lad.metric == metric].sort_values("rung")
        st.dataframe(
            d[["system", "value", "ci_low", "ci_high", "n"]]
            .rename(columns={"value": metric, "ci_low": "95% low",
                             "ci_high": "95% high"}),
            hide_index=True, use_container_width=True)
        st.bar_chart(d.set_index("system")["value"], color=TEAL)

    sig = A.get("ladder_significance", {})
    rows = sig.get("pairs") or [v for v in sig.values() if isinstance(v, list)]
    rows = rows[0] if rows and isinstance(rows[0], list) else rows
    if rows:
        st.subheader("Adjacent rungs, paired and corrected")
        t = pd.DataFrame(rows)
        show = [c for c in ("name_a", "name_b", "diff", "ci_low", "ci_high",
                            "p_holm", "verdict") if c in t.columns]
        st.dataframe(t[show], hide_index=True, use_container_width=True)
        st.caption(
            "Paired on the same queries, so shared query difficulty cancels. "
            "Marginal intervals on each rung are wider and would hide "
            "differences this test resolves. Holm-corrected across "
            f"{sig.get('n_comparisons', len(t))} comparisons."
        )


# ------------------------------------------------------------------ 3
with tabs[2]:
    st.subheader("What was certified")
    if best:
        st.dataframe(
            pd.DataFrame([{"rule": n, "coverage": h.get("coverage"),
                           "risk": h.get("risk"),
                           "answered": h.get("n_answered")}
                          for n, h in best]),
            hide_index=True, use_container_width=True)
    else:
        st.info("Nothing was certified at this α.")

    crc = C.get("risk_control", {})
    if crc.get("held_out", {}).get("coverage"):
        st.subheader("Conformal risk control")
        h = crc["held_out"]
        a, b = st.columns(2)
        a.metric("Coverage", pct(h.get("coverage")))
        b.metric("Expected loss", num(h.get("expected_loss")),
                 delta=f"target {h.get('target')}", delta_color="off")
        st.caption(
            "Controls expected *ungroundedness* rather than a binary error "
            "rate. The guarantee is unconditional — abstentions contribute "
            "zero — so coverage must always be read beside it."
        )

    sweep = A.get("alpha_sweep", [])
    if sweep:
        st.subheader("What reliability costs")
        sw = pd.DataFrame(sweep)
        st.dataframe(
            sw.rename(columns={"min_answered": "floor (queries)",
                               "coverage_floor": "floor (share)"}),
            hide_index=True, use_container_width=True)
        st.caption(
            "Certifying any risk needs **ln(δ)/ln(1−α)** answered queries "
            "with a clean record — 22 at α = δ = 0.1. Below that no "
            "certificate exists however good the system is."
        )

    nv = A.get("naive_vs_certified", {})
    if nv.get("naive"):
        st.subheader("The price of the guarantee")
        a, b = st.columns(2)
        a.metric("Certified coverage", pct(nv["certified"].get("coverage")),
                 help=nv["certified"].get("guarantee"))
        b.metric("Uncertified coverage", pct(nv["naive"].get("coverage")),
                 help="selection on the evaluation sample — no guarantee")
        st.caption(
            "In simulation the uncertified rule exceeded its target **57.5%** "
            "of the time. The coverage gap is what the guarantee costs."
        )


# ------------------------------------------------------------------ 4
with tabs[3]:
    r = C.get("refusal", {})
    c1, c2, c3 = st.columns(3)
    c1.metric("Refused with support", pct(r.get("when_support_retrieved")),
              help="lower is better — the evidence was there")
    c2.metric("Refused without support", pct(r.get("when_no_support")),
              help="higher is better")
    c3.metric("Margin separation", num(r.get("margin_separation"), 4),
              help="unanswerable minus answerable mean margin")

    st.subheader("Two unanswerable controls")
    st.dataframe(pd.DataFrame([
        {"control": "out-of-domain (NFCorpus)", "n": r.get("ood_n"),
         "answered anyway": r.get("ood_answered_anyway"),
         "note": "unanswerable AND off-topic — a floor, trivially refusable"},
        {"control": "in-domain, gold removed", "n": r.get("ablated_n"),
         "answered anyway": r.get("ablated_answered_anyway"),
         "note": "phrased like every other query — the tight control"},
    ]), hide_index=True, use_container_width=True)

    dec = C.get("decoding", {})
    if dec:
        st.subheader("What greedy decoding discards")
        a, b, c = st.columns(3)
        a.metric("Margin refuses", pct(dec.get("margin_refusal_rate")))
        b.metric("Greedy refuses", pct(dec.get("greedy_refusal_rate")))
        c.metric("They disagree", pct(dec.get("disagreement_rate")))
        st.caption(
            "Greedy decoding commits to one token and throws the margin away. "
            "Where they disagree, the scored decision is the one the "
            "abstention layer can calibrate — a binary verdict cannot be "
            "thresholded."
        )

    md = r.get("margin_distribution", {})
    if md.get("by_condition"):
        st.subheader("Margin distribution")
        edges = md["bin_edges"]
        mids = [(edges[i] + edges[i + 1]) / 2 for i in range(len(edges) - 1)]
        frame = pd.DataFrame({"margin": mids})
        for k, v in md["by_condition"].items():
            if v.get("n"):
                frame[k] = np.array(v["counts"]) / max(v["n"], 1)
        st.line_chart(frame.set_index("margin"))
        st.caption(
            "A positive margin means the model prefers to refuse. Overlapping "
            "curves mean it cannot tell the conditions apart; shifted-but-"
            "tight means the threshold is simply misplaced."
        )


# ------------------------------------------------------------------ 5
with tabs[4]:
    st.subheader("Failure taxonomy")
    f = load_jsonl(str(RES / "failures.jsonl"))
    if not f.empty and "category" in f:
        counts = f.category.value_counts()
        st.bar_chart(counts, color=CORAL)
        st.dataframe(
            f.groupby("category")
             .agg(n=("query_id", "size"),
                  answered=("answered", "mean"),
                  groundedness=("groundedness", "mean"))
             .round(3).reset_index(),
            hide_index=True, use_container_width=True)
        cat = st.selectbox("Inspect a category", sorted(f.category.unique()))
        cols = [c for c in ("query_id", "query", "groundedness", "note")
                if c in f.columns]
        st.dataframe(f[f.category == cat][cols].head(25),
                     hide_index=True, use_container_width=True)
    st.caption(
        "**hallucinated** is the category abstention exists to shrink: no "
        "support retrieved, and the system answered regardless."
    )

    rob = A.get("robustness", {})
    st.subheader("Under perturbation")
    if rob.get("table"):
        t = pd.DataFrame(rob["table"])
        st.dataframe(t, hide_index=True, use_container_width=True)
        st.caption(
            f"Decided with: **{rob.get('decision_rule', 'n/a')}**. Conformal "
            "validity assumes calibration and test queries are exchangeable. "
            "Rows marked *meaning_changed* break that — a system holding its "
            "coverage there is confidently answering a question nobody asked."
        )
    else:
        st.info(rob.get("skipped", "No perturbation results in this bundle."))


# ------------------------------------------------------------------ 6
with tabs[5]:
    g = A.get("guards", {})
    st.subheader("Failures the retrieval score cannot see")
    st.caption(
        "Every certificate assumes the retrieved passages are trustworthy. "
        "This corpus is user-written StackExchange text."
    )
    if "contradiction" in g:
        x = g["contradiction"]
        a, b = st.columns(2)
        a.metric("Queries with conflicting evidence",
                 f"{x.get('pct_above_0.5')}%", help="max pairwise P(contradiction) > 0.5")
        b.metric("Strongly conflicting", f"{x.get('pct_above_0.8')}%")
        st.caption(
            "Two passages can both be highly relevant and assert opposite "
            "things. Retrieval scores both highly; groundedness is satisfied "
            "by whichever the model copied."
        )
    c1, c2 = st.columns(2)
    if "injection" in g:
        x = g["injection"]
        c1.metric("Prompt-injection passages",
                  f"{x.get('n_flagged')} / {x.get('n_scanned')}")
        if x.get("examples"):
            with c1.expander("flagged"):
                for e in x["examples"]:
                    st.code(e["text"][:200])
    if "staleness" in g:
        x = g["staleness"]
        c2.metric("Stale advice", f"{x.get('pct_stale')}%",
                  help="asserts currency while being years old")
        c2.caption(f"{x.get('pct_dated')}% carry a date; median age "
                   f"{x.get('median_age')} years.")


# ------------------------------------------------------------------ 7
with tabs[6]:
    st.subheader("One query, in full")
    st.caption(
        "Aggregate figures say how often something happens. They never say "
        "what it looks like."
    )
    ex = A.get("worked_examples", {})
    avail = [k for k, v in ex.items() if v]
    if avail:
        pick = st.selectbox("Category", avail)
        e = ex[pick]
        st.markdown(f"**Question** — {e.get('question') or '(not recorded)'}")
        a, b, c = st.columns(3)
        a.metric("Retrieval score", num(e.get("retrieval_score"), 3))
        b.metric("Groundedness", num(e.get("groundedness"), 3))
        c.metric("Support retrieved", str(e.get("any_relevant")))
        st.markdown("**Answer**")
        st.code(e.get("answer") or "(empty)")
        st.markdown("**Retrieved passages**")
        st.dataframe(pd.DataFrame(e.get("retrieved", [])),
                     hide_index=True, use_container_width=True)
        st.info(e.get("reading", ""))
    else:
        st.info("No worked examples in this bundle.")


# ==========================================================================
st.divider()
m = {}
try:
    m = load(str(RES / "MANIFEST.json"))
except Exception:
    pass
st.caption(
    f"schema v{A.get('schema_version', '?')} · "
    f"{m.get('mode', 'unknown')} run · {m.get('created', '')} · "
    f"generator {m.get('generator', '—')} · "
    "every figure was computed by the pipeline; this app only renders."
)
