# Viewing the results

Three ways to read the same bundle. None needs a GPU, model weights, or a
network — the pipeline computed every number when it ran, and all three only
render. A figure that recomputes can disagree with the bundle it claims to
show.

All three accept either an unpacked `results/` folder or the
`results_bundle.zip` that step 13 writes.

## 1. Command line — `report.py`

The version that works over SSH and needs nothing but pandas.

```bash
python report.py                      # the whole report, to the terminal
python report.py --html report.html   # one self-contained file
python report.py --figures figs/      # four PNGs as well
```

Figures: the ladder with intervals, the outcome taxonomy, the risk–coverage
curve, and the refusal-margin distribution split by condition.

## 2. Notebook — `notebooks/project_report.ipynb`

Open and Run All. Takes a few seconds, no GPU. The bootstrap cell clones the
repository if run in Colab and unpacks the bundle if it finds one.

## 3. Interactive — `app.py`

```bash
pip install -r requirements-app.txt
streamlit run app.py
```

Seven tabs: Overview, Retrieval, Certificates, Refusal, Failures, Guards,
Examples. Useful when someone wants to ask "what about *this* query" rather
than read a fixed document.

### Deploying it

Streamlit Community Cloud serves it free from the repository: point it at
`app.py` and `requirements-app.txt`. The bundle is about 5 MB and lives in
git, so there is nothing else to configure — no secrets, no storage, no
model downloads.

## What each is for

| | Best at |
|---|---|
| `report.py` | reading quickly, pasting into a document, SSH |
| notebook | the submitted artefact — narrative beside figures |
| `app.py` | demonstrating, and answering follow-up questions live |
