# Viewing the results

Three ways to read the same bundle. None needs a GPU, model weights, or a
network. All three accept either an unpacked `results/` folder or the
`results_bundle.zip` that step 13 writes.

## 1. Command line — `report.py`

```bash
python report.py                      # the whole report, to the terminal
python report.py --html report.html   # one self-contained file
python report.py --figures figs/      # four PNGs as well
```

Needs only pandas and matplotlib; works over SSH.

## 2. Notebook — `notebooks/project_report.ipynb`

Open and Run All. Under two seconds on a fresh kernel. The bootstrap cell
clones the repository if run in Colab and unpacks a bundle if it finds one.

## 3. Interactive audit — `app.py`

```bash
pip install -r requirements-app.txt
streamlit run app.py
```

**This one is not a dashboard of saved numbers.** The certificate is
re-derived in-session from per-query scores using `rag.abstention` — the same
fixed-sequence procedure the pipeline ran. Moving α, δ, the calibration share
or the split seed **refits every rule** rather than looking up a cached
answer.

That makes three things visible that a static report cannot show:

**The cost of reliability, as a curve.** The α sweep runs the real search at
each target. It ends in infeasibility rather than at zero, because the
minimum certifiable sample ⌈ln δ / ln(1−α)⌉ rises as α falls.

**Which rule wins, and that it changes.** At α = 0.10 the best pair is
groundedness + refusal margin; at α = 0.40 retrieval + groundedness overtakes
it. A single reported operating point hides that.

**The nearest evaluated question to whatever you type.** The search ranks
rather than filters, scoring rare words above common ones and counting words
that appear nowhere in the corpus *against* the match. Two earlier versions
both scored a sentence of function words as a near-perfect hit; the current
one does not, and `tests/test_search.py` keeps it that way.

**The decision on one query, against the truth.** The explorer leads with a
verdict — the certified rule answers or abstains — and then says what that
cost. Four readings, all reachable in the real data:

| rule | outcome | reading |
|---|---|---|
| answers | correct | inside the certified region, and right |
| answers | wrong | an error inside the α budget — bounded, not forbidden |
| abstains | **correct** | the price of the guarantee, in one query |
| abstains | wrong | the rule doing exactly what it is for |

The third row is the one worth looking at. One evaluated query is correct and
declined by a slack of 0.026.

**The decision on one query.** The explorer shows, for any evaluated query,
how far each score sits above or below its certified threshold. One query in
the test set is *correct* and abstained on by a slack of 0.026 — the price of
the guarantee, made concrete.

### Sampling variability

The split seed is exposed deliberately. A certificate that moves a lot when
the calibration/evaluation split is redrawn rests on thin evidence, and that
is worth being able to see rather than infer.

### Why there is no live inference

Answering a new question needs a 1.5B generator, a 78k-chunk index and two
cross-encoders — roughly 4 GB of weights that will not fit a free container.
The deeper reason is that **a conformal guarantee is a property of a
calibrated population, not of a single prediction**: an answer to an
arbitrary typed question could be produced, but not certified, and showing it
beside certified numbers would misrepresent what the bound covers. The
explorer therefore works over the 1,498 queries the pipeline actually scored,
where every figure is auditable against the retrieved evidence.

To answer arbitrary questions, run the pipeline locally: `python run_rag.py`.

### Deploying

Streamlit Community Cloud serves it from the repository: point it at `app.py`
and `requirements-app.txt`. `results/` is about 5 MB and lives in git, so
there is nothing else to configure — no secrets, no storage, no model
downloads.

## Which to use

| | Best at |
|---|---|
| `report.py` | reading quickly, pasting into a document, SSH |
| notebook | the submitted artefact — narrative beside figures |
| `app.py` | interrogating the guarantee, and demonstrating it live |
