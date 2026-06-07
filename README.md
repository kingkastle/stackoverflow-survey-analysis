# A Decade of Developers: Stack Overflow Survey 2015 vs. 2025

A Udacity Data Science Nanodegree project — *Write a Data Science Blog Post* — that
analyzes how the global software-developer community changed between the **2015**
and **2025** Stack Overflow Developer Surveys, following the **CRISP-DM** process.

The whole analysis runs in a reproducible **Docker / JupyterLab** environment.

---

## Motivation

The Stack Overflow Developer Survey is one of the largest annual snapshots of the
software industry. Comparing the **2015** and **2025** editions lets us answer
some genuinely interesting questions about a decade of change:

1. **How has the developer workforce changed?** (experience, geography)
2. **How has developer compensation evolved?**
3. **How widespread is AI-tool adoption in 2025, and who adopts fastest?**
   *(creative insight)*
4. **Which factors most strongly predict whether a developer is a high earner,
   and how accurately can we predict it?** *(machine learning)*
5. **Prediction scenario:** what does the model say about a brand-new developer
   profile?

---

## Summary of results

| Question | Headline finding |
|---|---|
| **Q1 — Workforce** | The community matured sharply: developers with **11+ years** of experience grew from ~24% (2015) to **60%** (2025), while the 0–2 year share collapsed from ~20% to **<2%**. |
| **Q2 — Compensation** | Median **US** developer pay rose from **$90k** (2015) to **$150k** (2025), a **~67%** increase, with a heavily right-skewed distribution. |
| **Q3 — AI adoption** | **~78%** of responding developers use AI tools. Adoption is high at *every* experience level (≈72–87%); **mid-career (2–5 yr) developers adopt most**, defying the "veterans resist AI" stereotype. |
| **Q4 — Drivers of pay** | A Random Forest reached **~79% accuracy** and **0.875 ROC-AUC**. **Country, years of experience, and organization size** are the strongest predictors of high earnings. |
| **Q5 — Scenario** | A senior US developer at a large firm scores an **~89%** high-earner probability; an otherwise-similar junior in a smaller market scores **~2%** — showing how strongly geography and seniority drive pay. |

A non-technical write-up of these findings is in [`blog_post.md`](blog_post.md).

---

## Libraries used

| Library | Purpose |
|---|---|
| `pandas`, `numpy` | Data loading, cleaning, and wrangling |
| `scikit-learn` | Modeling pipeline, encoding, Random Forest / Logistic Regression, metrics |
| `matplotlib`, `seaborn` | Visualizations |
| `jupyterlab`, `nbconvert` | Notebook authoring and headless execution |

Exact pinned versions are in [`requirements.txt`](requirements.txt).

---

## Data

The raw survey CSVs are **not committed** to the repo (the 2025 file is ~141 MB,
above GitHub's 100 MB file limit). They are downloaded on demand from the public
[StackExchange/Survey](https://github.com/StackExchange/Survey) archive:

- **2015 results:** https://media.githubusercontent.com/media/StackExchange/Survey/refs/heads/main/packages/archive/2015/results.csv
- **2025 results:** https://media.githubusercontent.com/media/StackExchange/Survey/refs/heads/main/packages/archive/2025/results.csv

Run `python scripts/download_data.py` (see below) to fetch both into `data/`.

## How to run (Docker)

The project is fully containerized — no local Python setup required.

```bash
# 1. Build the image (installs the data-science stack)
docker compose build

# 2. Download the survey data (2015 + 2025) into ./data
docker compose run --rm notebook python scripts/download_data.py

# 3a. Launch JupyterLab interactively at http://localhost:8888 (no token)
docker compose up

# 3b. ...or execute the whole notebook headlessly
docker compose run --rm notebook \
  jupyter nbconvert --to notebook --execute --inplace \
  notebooks/stackoverflow_survey_analysis.ipynb
```

To regenerate the notebook from its source script:

```bash
docker compose run --rm notebook python scripts/build_notebook.py
```

---

## Files in this repository

| Path | Description |
|---|---|
| `Dockerfile` | Python 3.12 image with the pinned data-science stack + JupyterLab |
| `docker-compose.yml` | Mounts the project and exposes JupyterLab on port 8888 |
| `requirements.txt` | Pinned Python dependencies |
| `scripts/download_data.py` | Downloads the 2015 & 2025 survey CSVs into `data/` |
| `scripts/build_notebook.py` | Generates the analysis notebook from source (reproducible) |
| `notebooks/stackoverflow_survey_analysis.ipynb` | **Main deliverable** — full CRISP-DM analysis with outputs |
| `blog_post.md` | Non-technical blog post summarizing the findings |
| `data/` | Survey CSVs (git-ignored; recreate with `download_data.py`) |
| `.gitignore` | Excludes large data files, caches, checkpoints |

---

## Methodology notes (CRISP-DM)

- **Data Understanding** — Survey data is wide and sparse; the 2015 CSV ships with
  a two-row header (read with `header=1`).
- **Data Preparation** — Salaries were trimmed to a plausible `$1k–$400k` range to
  remove data-entry noise; the target is a **median split** (`high_earner`) to
  sidestep the heavy salary skew. Numeric features are median-imputed; categorical
  features keep missing values as an explicit `"Missing"` category and are one-hot
  encoded, with high-cardinality `Country` reduced to the top categories.
- **Modeling & Evaluation** — A scikit-learn `Pipeline` prevents leakage by fitting
  preprocessing on the training fold only. Models are evaluated on a held-out 25%
  test set with accuracy, precision, recall, F1, and ROC-AUC.

---

## Acknowledgements

- **Data:** [Stack Overflow Annual Developer Survey](https://survey.stackoverflow.co/),
  via the [StackExchange/Survey](https://github.com/StackExchange/Survey) archive
  (2015 and 2025 result sets). Data is provided under the Open Database License (ODbL).
- Built for the **Udacity Data Science Nanodegree**.
- Analysis and code are original to this project; general references include the
  scikit-learn documentation and the Stack Overflow / Kaggle communities.
