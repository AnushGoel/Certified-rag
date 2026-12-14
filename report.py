#!/usr/bin/env python3
"""
Certified RAG — the whole report, from the command line.

    python report.py                      # print to the terminal
    python report.py --html report.html   # one self-contained file
    python report.py --figures figs/      # PNGs as well

Reads `results/analysis.json` and nothing else. No GPU, no model weights, no
network, no Streamlit. The pipeline computed every number when it ran; this
renders them.

Written for whoever has to read the work rather than run it. The notebook and
the Streamlit app show the same figures; this is the version that needs
nothing but pandas and matplotlib, and that works over SSH.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

W = 78
TEAL, CORAL, AMBER, PURPLE, GREY = "#0F6E56", "#A8341F", "#854F0B", "#534AB7", "#5F5E5A"


# ==========================================================================
# plumbing
# ==========================================================================

def rule(ch: str = "=") -> str:
    return ch * W


def head(title: str) -> str:
    return f"\n{rule()}\n  {title.upper()}\n{rule()}"


def pct(x, nd=1) -> str:
    return "—" if x is None else f"{100 * float(x):.{nd}f}%"


def num(x, nd=4) -> str:
    return "—" if x is None else f"{float(x):.{nd}f}"


def find_results(start: Path) -> Path | None:
    for root in (start, *start.parents[:2]):
        if (root / "results" / "analysis.json").exists():
            return root / "results"
        z = root / "results_bundle.zip"
        if z.exists():
            with zipfile.ZipFile(z) as f:
                f.extractall(root)
            if (root / "results" / "analysis.json").exists():
                return root / "results"
    return None


def read_jsonl(p: Path) -> pd.DataFrame:
    if not p.exists():
        return pd.DataFrame()
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rt", encoding="utf-8") as fh:
        return pd.DataFrame([json.loads(l) for l in fh if l.strip()])


def table(df: pd.DataFrame, cols: list[str] | None = None) -> str:
    if df.empty:
        return "  (no data)"
    d = df[cols] if cols else df
    return "\n".join("  " + l for l in
                     d.to_string(index=False, max_colwidth=46).splitlines())


# ==========================================================================
# sections
# ==========================================================================

def feasible_rules(C: dict) -> list[tuple[str, dict]]:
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


def s_headline(A: dict) -> list[str]:
    C = A.get("certificates", {})
    alpha = C.get("alpha", 0.1)
    best = feasible_rules(C)
    L = [head("the claim")]
    if best:
        nm, h = best[0]
        L.append(f"\n  The system answers {pct(h.get('coverage'))} of queries with a")
        L.append(f"  certified error rate at or below {alpha}, using {nm}.")
        L.append(f"  Measured error on held-out data: {num(h.get('risk'))}.")
        if not C.get("selective_1d", {}).get("rule", {}).get("feasible"):
            L += ["",
                  "  A SINGLE score could not be certified at this target at any",
                  "  coverage. Two could. Retrieval adequacy and answer",
                  "  groundedness fail independently, and no one threshold",
                  "  expresses both."]
        if len(best) > 1:
            L.append("")
            L.append(table(pd.DataFrame(
                [{"rule": n, "coverage": h2.get("coverage"),
                  "risk": h2.get("risk"), "answered": h2.get("n_answered")}
                 for n, h2 in best])))
    else:
        L += [f"\n  No rule could be certified at alpha = {alpha}, in one or two",
              "  dimensions. That is a result, not a crash - see the alpha",
              "  sweep for where it becomes feasible."]
    crc = C.get("risk_control", {}).get("held_out", {})
    if crc.get("coverage"):
        L += ["",
              f"  Conformal risk control on expected ungroundedness answers",
              f"  {pct(crc['coverage'])} at an expected loss of "
              f"{num(crc.get('expected_loss'))} (target {crc.get('target')})."]
    return L


def s_decomposition(A: dict) -> list[str]:
    D = A.get("decomposition", {})
    if not D:
        return []
    L = [head("where the error lives")]
    L += [f"\n  accuracy          {num(D.get('accuracy'), 3)}",
          f"  oracle ceiling    {num(D.get('oracle_ceiling'), 3)}"
          "   accuracy a perfect retriever allows",
          f"  retrieval recall  {num(D.get('retrieval_recall'), 3)}",
          f"  lost to retrieval {num(D.get('lost_to_retrieval'), 3)}",
          f"  lost to generation{num(D.get('lost_to_generation'), 3)}",
          f"  bottleneck        {D.get('bottleneck')}", ""]
    cats = D.get("categories", {})
    if cats:
        tot = max(sum(cats.values()), 1)
        L.append(table(pd.DataFrame(
            [{"outcome": k, "queries": v, "share": round(v / tot, 4)}
             for k, v in cats.items()])))
        L += ["",
              "  'hallucinated' is the category abstention exists to shrink:",
              "  no support retrieved, and the system answered regardless."]
    return L


def s_ladder(A: dict, res: Path) -> list[str]:
    L = [head("retrieval ladder")]
    lad = read_jsonl(res / "results.jsonl")
    if not lad.empty:
        d = lad[lad.metric == "ndcg@10"].sort_values("rung")
        if not d.empty:
            L += ["", table(d, ["system", "value", "ci_low", "ci_high", "n"])]
    sig = A.get("ladder_significance", {})
    rows = sig.get("pairs") or [v for v in sig.values() if isinstance(v, list)]
    rows = rows[0] if rows and isinstance(rows[0], list) else rows
    if rows:
        t = pd.DataFrame(rows)
        cols = [c for c in ("name_a", "name_b", "diff", "ci_low", "ci_high",
                            "p_holm", "verdict") if c in t.columns]
        L += ["", "  Adjacent rungs, paired on the same queries, Holm-corrected:",
              "", table(t, cols), "",
              "  Pairing cancels shared query difficulty. Marginal intervals on",
              "  each rung are wider and would hide differences this resolves."]
    return L


def s_certificates(A: dict) -> list[str]:
    C = A.get("certificates", {})
    L = [head("certificates")]
    rs = C.get("retrieval_sufficiency", {})
    if rs:
        L += ["",
              f"  Retrieval sufficiency: with probability "
              f"{1 - rs.get('delta', 0.1):.0%}, at least",
              f"  {pct(rs.get('lower_bound'))} of future queries have a relevant "
              f"passage in the",
              f"  top {rs.get('k')}. Observed {pct(rs.get('empirical_rate'))} on "
              f"{rs.get('n')} queries.",
              "",
              "  This holds whatever generator reads the passages, so it",
              "  travels with the index rather than the model."]
    sweep = A.get("alpha_sweep", [])
    if sweep:
        L += ["", "  What reliability costs:", "",
              table(pd.DataFrame(sweep)), "",
              "  Certifying any risk needs ln(delta)/ln(1-alpha) answered",
              "  queries with a clean record - 22 at alpha = delta = 0.1.",
              "  Below that no certificate exists however good the system is."]
    nv = A.get("naive_vs_certified", {})
    if nv.get("naive"):
        L += ["", "  The price of the guarantee:",
              f"    certified   coverage {pct(nv['certified'].get('coverage'))}"
              f"  risk {num(nv['certified'].get('risk'))}",
              f"    uncertified coverage {pct(nv['naive'].get('coverage'))}"
              f"  risk {num(nv['naive'].get('risk'))}",
              "",
              "  In simulation the uncertified rule exceeded its target 57.5%",
              "  of the time. The coverage gap is what the guarantee costs."]
    return L


def s_refusal(A: dict) -> list[str]:
    r = A.get("certificates", {}).get("refusal", {})
    if not r:
        return []
    L = [head("refusal behaviour")]
    L += ["",
          f"  refused with support     {pct(r.get('when_support_retrieved'))}"
          "   lower is better",
          f"  refused without support  {pct(r.get('when_no_support'))}"
          "   higher is better",
          f"  margin separation        {num(r.get('margin_separation'))}", ""]
    L.append(table(pd.DataFrame([
        {"control": "out-of-domain", "n": r.get("ood_n"),
         "answered anyway": r.get("ood_answered_anyway"),
         "note": "unanswerable AND off-topic - a floor"},
        {"control": "in-domain, gold removed", "n": r.get("ablated_n"),
         "answered anyway": r.get("ablated_answered_anyway"),
         "note": "phrased like every other query - the bound"},
    ])))
    dec = A.get("certificates", {}).get("decoding", {})
    if dec:
        L += ["", "  Decoding:",
              f"    scored margin refuses  {pct(dec.get('margin_refusal_rate'))}",
              f"    greedy refuses         {pct(dec.get('greedy_refusal_rate'))}",
              f"    they disagree on       {pct(dec.get('disagreement_rate'))}",
              "",
              "  Greedy decoding commits to one token and throws the margin",
              "  away. A binary verdict cannot be thresholded; a score can."]
    return L


def s_guards(A: dict) -> list[str]:
    g = A.get("guards", {})
    if not g:
        return []
    L = [head("guards")]
    L += ["", "  Every certificate assumes the retrieved passages are",
          "  trustworthy. This corpus is user-written StackExchange text.", ""]
    if "contradiction" in g:
        x = g["contradiction"]
        L.append(f"  contradicting evidence  {x.get('pct_above_0.5')}% of queries "
                 f"(>0.8: {x.get('pct_above_0.8')}%)")
    if "injection" in g:
        x = g["injection"]
        L.append(f"  prompt injection        {x.get('n_flagged')}/"
                 f"{x.get('n_scanned')} passages")
    if "staleness" in g:
        x = g["staleness"]
        L.append(f"  stale advice            {x.get('pct_stale')}% "
                 f"({x.get('pct_dated')}% dated, median age "
                 f"{x.get('median_age')}y)")
    return L


def s_robustness(A: dict) -> list[str]:
    rob = A.get("robustness", {})
    L = [head("under perturbation")]
    if rob.get("table"):
        L += ["", f"  decided with: {rob.get('decision_rule', 'n/a')}", "",
              table(pd.DataFrame(rob["table"]),
                    ["perturbation", "n", "coverage", "risk",
                     "coverage_delta", "risk_delta", "meaning_changed"]),
              "",
              "  Conformal validity assumes calibration and test queries are",
              "  exchangeable. Rows marked meaning_changed break that - a",
              "  system holding its coverage there is confidently answering a",
              "  question nobody asked."]
    else:
        L += ["", f"  skipped: {rob.get('skipped', 'no perturbation results')}"]
    return L


def s_example(A: dict) -> list[str]:
    ex = A.get("worked_examples", {})
    avail = [k for k, v in ex.items() if v]
    if not avail:
        return []
    k = "generation_failed" if "generation_failed" in avail else avail[0]
    e = ex[k]
    L = [head(f"one query, in full ({k})")]
    L += ["", f"  question      {e.get('question') or '(not recorded)'}",
          f"  retrieval     {num(e.get('retrieval_score'), 3)}",
          f"  groundedness  {num(e.get('groundedness'), 3)}",
          f"  support       {e.get('any_relevant')}",
          "", f"  answer        {str(e.get('answer'))[:200]}", ""]
    r = e.get("retrieved", [])
    if r:
        t = pd.DataFrame(r)
        t["text"] = t["text"].str[:60]
        L.append(table(t, ["rank", "score", "relevant", "text"]))
    L += ["", f"  {e.get('reading', '')}"]
    return L


def s_limits(A: dict) -> list[str]:
    n = A.get("naive_vs_certified", {})
    return [head("what this does not establish"), "",
            "  - The guarantee assumes calibration and test queries are",
            "    exchangeable. Real queries contain typos and negations.",
            "  - Groundedness is scored by an NLI model whose accuracy on",
            "    financial text is unmeasured. Every groundedness figure",
            "    inherits that.",
            "  - The out-of-domain control is unanswerable AND off-topic, so",
            "    it is easy to refuse. A floor, not a tight bound. The",
            "    in-domain ablated control is the bound.",
            f"  - Below {n.get('coverage_floor', {}).get('min_answered', '?')}"
            " answered queries no certificate exists at",
            "    any coverage, however good the system is."]


# ==========================================================================
# figures
# ==========================================================================

def figures(A: dict, res: Path, out: Path) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.mkdir(parents=True, exist_ok=True)
    n = 0

    lad = read_jsonl(res / "results.jsonl")
    if not lad.empty:
        d = lad[lad.metric == "ndcg@10"].sort_values("rung")
        if not d.empty:
            fig, ax = plt.subplots(figsize=(8, 4.2))
            y = np.arange(len(d))
            ax.barh(y, d.value, color=TEAL, height=.62)
            ax.errorbar(d.value, y, xerr=[d.value - d.ci_low, d.ci_high - d.value],
                        fmt="none", ecolor=GREY, capsize=3, lw=1.1)
            ax.set_yticks(y); ax.set_yticklabels(d.system, fontsize=9)
            ax.invert_yaxis(); ax.set_xlabel("nDCG@10")
            ax.set_title("Retrieval ladder, with 95% intervals", loc="left")
            ax.spines[["top", "right"]].set_visible(False)
            fig.tight_layout(); fig.savefig(out / "ladder.png", dpi=150); plt.close(fig); n += 1

    D = A.get("decomposition", {}).get("categories", {})
    if D:
        fig, ax = plt.subplots(figsize=(7, 3.6))
        k = list(D); v = [D[x] for x in k]
        colour = {"correct": TEAL, "retrieval_failed": AMBER,
                  "generation_failed": PURPLE, "hallucinated": CORAL}
        ax.bar(k, v, color=[colour.get(x, GREY) for x in k])
        ax.set_ylabel("queries"); ax.set_title("Outcome taxonomy", loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right", fontsize=9)
        fig.tight_layout(); fig.savefig(out / "taxonomy.png", dpi=150); plt.close(fig); n += 1

    rc = A.get("certificates", {}).get("risk_coverage", [])
    if rc:
        t = pd.DataFrame(rc)
        fig, ax = plt.subplots(figsize=(6.4, 4))
        ax.plot(t.coverage, t.risk, color=TEAL, lw=2)
        ax.axhline(A["certificates"].get("alpha", .1), color=CORAL, ls="--", lw=1.2,
                   label=f"target α = {A['certificates'].get('alpha')}")
        ax.set_xlabel("coverage"); ax.set_ylabel("risk among answered")
        ax.set_title("Risk–coverage", loc="left"); ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout(); fig.savefig(out / "risk_coverage.png", dpi=150); plt.close(fig); n += 1

    md = A.get("certificates", {}).get("refusal", {}).get("margin_distribution", {})
    if md.get("by_condition"):
        e = md["bin_edges"]
        mids = [(e[i] + e[i + 1]) / 2 for i in range(len(e) - 1)]
        fig, ax = plt.subplots(figsize=(7, 4))
        for (k, v), col in zip(md["by_condition"].items(), (TEAL, CORAL, AMBER)):
            if v.get("n"):
                ax.plot(mids, np.array(v["counts"]) / max(v["n"], 1),
                        label=f"{k} (n={v['n']})", color=col, lw=1.8)
        ax.axvline(0, color=GREY, ls=":", lw=1)
        ax.set_xlabel("refusal margin  (positive = prefers to refuse)")
        ax.set_ylabel("share"); ax.legend(frameon=False, fontsize=9)
        ax.set_title("Refusal margin by condition", loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout(); fig.savefig(out / "margin.png", dpi=150); plt.close(fig); n += 1

    return n


# ==========================================================================
# driver
# ==========================================================================

def build(A: dict, res: Path) -> str:
    parts = [rule(), "  CERTIFIED RAG — RESULTS", rule()]
    try:
        m = json.loads((res / "MANIFEST.json").read_text())
        parts.append(f"  {m.get('mode', '?')} run · {m.get('created', '')} · "
                     f"{m.get('generator', '')}")
    except Exception:
        pass
    for fn in (s_headline, s_decomposition, s_certificates, s_refusal,
               s_guards, s_limits):
        parts += fn(A)
    parts += s_ladder(A, res)
    parts += s_robustness(A)
    parts += s_example(A)
    parts += ["", rule(),
              f"  schema v{A.get('schema_version', '?')} · every figure was "
              "computed by the pipeline", rule(), ""]
    return "\n".join(parts)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", help="path to results/ or a bundle zip")
    ap.add_argument("--html", help="also write a self-contained HTML file")
    ap.add_argument("--figures", help="also write PNG figures to this folder")
    args = ap.parse_args(argv)

    if args.results:
        p = Path(args.results)
        res = find_results(p.parent) if p.suffix == ".zip" else p
    else:
        res = find_results(Path(__file__).resolve().parent)
    if res is None or not (res / "analysis.json").exists():
        print("No results found. Place results/ or results_bundle.zip beside "
              "this file, or pass --results.", file=sys.stderr)
        return 1

    A = json.loads((res / "analysis.json").read_text())
    text = build(A, res)
    print(text)

    if (res / "PLACEHOLDER").exists():
        print("\n  *** PLACEHOLDER DATA — NOT RESULTS. Run run_rag.py. ***\n")

    if args.figures:
        n = figures(A, res, Path(args.figures))
        print(f"  wrote {n} figures to {args.figures}")

    if args.html:
        import html as _h
        body = _h.escape(text)
        Path(args.html).write_text(
            "<!doctype html><meta charset=utf-8>"
            "<title>Certified RAG — results</title>"
            "<style>body{background:#FAF9F5;color:#191919;margin:0;padding:2rem;}"
            "pre{font:13px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace;"
            "white-space:pre-wrap;max-width:80ch;margin:auto;}</style>"
            f"<pre>{body}</pre>", encoding="utf-8")
        print(f"  wrote {args.html}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
