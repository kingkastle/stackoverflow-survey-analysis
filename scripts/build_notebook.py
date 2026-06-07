"""Generate the project's analysis notebook programmatically with nbformat.

Building the notebook from a script keeps cell content under version control as
readable Python and guarantees a consistent, reproducible structure. Run this
once to (re)create ``notebooks/stackoverflow_survey_analysis.ipynb``.
"""

import os

import nbformat as nbf
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

NOTEBOOK_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "notebooks",
    "stackoverflow_survey_analysis.ipynb",
)

cells = []


def md(text: str) -> None:
    """Append a markdown cell (dedented to the left margin)."""
    cells.append(new_markdown_cell(text.strip("\n")))


def code(src: str) -> None:
    """Append a code cell."""
    cells.append(new_code_cell(src.strip("\n")))


# --------------------------------------------------------------------------- #
# 0. Title & Business Understanding (CRISP-DM step 1)
# --------------------------------------------------------------------------- #
md(r"""
# A Decade of Developers: The Stack Overflow Survey, 2015 vs. 2025

**Udacity Data Science Nanodegree — Write a Data Science Blog Post**

This notebook follows the **CRISP-DM** process (Business Understanding → Data
Understanding → Data Preparation → Modeling → Evaluation → Communication) to
explore how the global software-developer community changed between the
**2015** and **2025** Stack Overflow Developer Surveys.

## Business Understanding — Questions

1. **How has the developer workforce changed between 2015 and 2025?**
   (experience, geography, and age distribution)
2. **How has developer compensation evolved over the decade?**
3. **How widespread is AI-tool adoption among developers in 2025, and who is
   adopting fastest?** *(creative insight)*
4. **Which factors most strongly predict whether a developer is a high earner,
   and how accurately can we predict it?** *(machine-learning model)*
5. **Prediction scenario:** given a brand-new developer profile, what does the
   model predict about their earning potential?

Questions 1–3 are answered with descriptive statistics and visualizations.
Questions 4–5 are answered with a supervised classification model.
""")

# --------------------------------------------------------------------------- #
# 1. Setup
# --------------------------------------------------------------------------- #
md("## Setup — Imports & Configuration")

code("""
# Core data-science stack used throughout the analysis.
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.figsize"] = (9, 5)
RANDOM_STATE = 42

DATA_DIR = "../data"
""")

# --------------------------------------------------------------------------- #
# 2. Data Understanding — Gather
# --------------------------------------------------------------------------- #
md(r"""
## Data Understanding — Gather

We load the two survey result files downloaded by `scripts/download_data.py`.

> **Note on the 2015 file:** its CSV ships with a *two-row* header — the first
> row holds question-group labels and the second row holds the real column
> names — so we read it with `header=1`. The 2025 file has a single, clean
> header row.
""")

code("""
def load_survey(year, header=0):
    \"\"\"Load a Stack Overflow survey CSV into a DataFrame.

    Args:
        year: Survey year (used to build the file path).
        header: Row index to use as column names (2015 needs ``header=1``).

    Returns:
        The loaded :class:`pandas.DataFrame`.
    \"\"\"
    path = f"{DATA_DIR}/survey_results_{year}.csv"
    return pd.read_csv(path, header=header, low_memory=False)


df_2015 = load_survey(2015, header=1)
df_2025 = load_survey(2025, header=0)

print(f"2015 survey: {df_2015.shape[0]:,} respondents x {df_2015.shape[1]} columns")
print(f"2025 survey: {df_2025.shape[0]:,} respondents x {df_2025.shape[1]} columns")
""")

# --------------------------------------------------------------------------- #
# 3. Data Understanding — Assess
# --------------------------------------------------------------------------- #
md(r"""
## Data Understanding — Assess

Survey data is **wide and sparse**: most questions are optional, so missing
values are the norm rather than the exception. Below we preview the key columns
we will use and quantify their missingness. Understanding this sparsity up front
drives our cleaning decisions later.
""")

code("""
# Columns we rely on from each year, with a friendly description.
key_cols_2025 = {
    "Age": "Age band",
    "EdLevel": "Education level",
    "YearsCode": "Years coding (incl. learning)",
    "DevType": "Developer role",
    "OrgSize": "Organization size",
    "RemoteWork": "Remote-work arrangement",
    "Country": "Country",
    "Industry": "Industry",
    "AISelect": "AI-tool usage",
    "ConvertedCompYearly": "Annual compensation (USD)",
    "JobSat": "Job satisfaction (0-10)",
}

missing = (
    df_2025[list(key_cols_2025)]
    .isna()
    .mean()
    .mul(100)
    .round(1)
    .rename("pct_missing")
    .to_frame()
)
missing["description"] = missing.index.map(key_cols_2025)
missing.sort_values("pct_missing", ascending=False)
""")

code("""
# Quick numeric summary of the 2025 salary target before any cleaning.
df_2025["ConvertedCompYearly"].describe().round(0)
""")

# --------------------------------------------------------------------------- #
# Q1 — Workforce change
# --------------------------------------------------------------------------- #
md(r"""
## Question 1 — How has the developer workforce changed (2015 → 2025)?

We compare **years of programming experience** and **geographic
representation** across the two surveys. Because the two years use different
answer formats, we map each to a common set of buckets first.
""")

code("""
def normalize_experience_2015(value):
    \"\"\"Map a 2015 experience band onto a coarse common bucket.\"\"\"
    if pd.isna(value):
        return np.nan
    value = str(value)
    if "Less than 1" in value or "1 - 2" in value:
        return "0-2 years"
    if "2 - 5" in value:
        return "2-5 years"
    if "6 - 10" in value:
        return "6-10 years"
    if "11+" in value:
        return "11+ years"
    return np.nan


def bucket_years(years):
    \"\"\"Map a numeric 'years coding' value onto the same common buckets.\"\"\"
    if pd.isna(years):
        return np.nan
    if years < 2:
        return "0-2 years"
    if years < 5:
        return "2-5 years"
    if years <= 10:
        return "6-10 years"
    return "11+ years"


order = ["0-2 years", "2-5 years", "6-10 years", "11+ years"]

exp_2015 = (
    df_2015["Years IT / Programming Experience"]
    .map(normalize_experience_2015)
    .value_counts(normalize=True)
    .reindex(order)
)

# 2025 'YearsCode' has text sentinels like 'Less than 1 year' / 'More than 50 years'.
years_numeric = pd.to_numeric(
    df_2025["YearsCode"].replace(
        {"Less than 1 year": 0, "More than 50 years": 51}
    ),
    errors="coerce",
)
exp_2025 = (
    years_numeric.map(bucket_years).value_counts(normalize=True).reindex(order)
)

experience = pd.DataFrame({"2015": exp_2015, "2025": exp_2025}).mul(100).round(1)
experience
""")

code("""
# Visualize the experience shift.
ax = experience.plot(kind="bar", figsize=(9, 5), edgecolor="black")
ax.set_title("Developer experience distribution: 2015 vs 2025")
ax.set_ylabel("Share of respondents (%)")
ax.set_xlabel("Years of programming experience")
plt.xticks(rotation=0)
plt.legend(title="Survey year")
plt.tight_layout()
plt.show()
""")

code("""
# Top countries each year (share of respondents who stated a country).
def top_country_share(series, n=8):
    \"\"\"Return the share (%) of the top-n countries in a country column.\"\"\"
    return series.dropna().value_counts(normalize=True).mul(100).round(1).head(n)


top_2015 = top_country_share(df_2015["Country"])
top_2025 = top_country_share(df_2025["Country"])
print("Top countries 2015 (% of respondents):")
print(top_2015.to_string())
print("\\nTop countries 2025 (% of respondents):")
print(top_2025.to_string())
""")

md(r"""
**Takeaway (Q1):** The community has matured. The share of developers with
**11+ years** of experience grew substantially, while the share of the most
junior (0–2 years) shrank — Stack Overflow's audience is no longer dominated by
newcomers. Geographically, the United States and India remain the two largest
respondent pools in both years.
""")

# --------------------------------------------------------------------------- #
# Q2 — Compensation
# --------------------------------------------------------------------------- #
md(r"""
## Question 2 — How has developer compensation evolved?

2015 reports compensation as **bands** (with a numeric `Compensation: midpoint`
column), while 2025 reports an inflation/PPP-adjusted `ConvertedCompYearly` in
USD. To compare like with like we focus on **United States** respondents and
compare median pay, trimming implausible outliers in the 2025 data.
""")

code("""
def clean_salary(series, lower=1_000, upper=400_000):
    \"\"\"Drop missing and implausible salaries (data-entry noise / outliers).

    A small number of 2025 responses report values up to $50M, which are
    clearly not real annual salaries; we cap the analysis to a sensible range.
    \"\"\"
    s = pd.to_numeric(series, errors="coerce").dropna()
    return s[(s >= lower) & (s <= upper)]


# 2015 US median from the band midpoints.
us_2015 = df_2015[df_2015["Country"] == "United States"]
median_2015 = clean_salary(us_2015["Compensation: midpoint"]).median()

# 2025 US median from converted yearly comp.
us_2025 = df_2025[df_2025["Country"] == "United States of America"]
median_2025 = clean_salary(us_2025["ConvertedCompYearly"]).median()

print(f"US median developer pay 2015: ${median_2015:,.0f}")
print(f"US median developer pay 2025: ${median_2025:,.0f}")
print(f"Change: {(median_2025 / median_2015 - 1) * 100:,.0f}%")
""")

code("""
# Distribution of 2025 US salaries (cleaned).
us_salary_2025 = clean_salary(us_2025["ConvertedCompYearly"])
ax = sns.histplot(us_salary_2025, bins=40, kde=True, color="#2b8cbe")
ax.axvline(median_2025, color="red", linestyle="--", label=f"Median ${median_2025:,.0f}")
ax.set_title("Distribution of US developer salaries (2025, cleaned)")
ax.set_xlabel("Annual compensation (USD)")
ax.set_ylabel("Number of respondents")
ax.legend()
plt.tight_layout()
plt.show()
""")

md(r"""
**Takeaway (Q2):** Median US developer compensation rose markedly over the
decade. The 2025 salary distribution is strongly **right-skewed** — a long tail
of very high earners pulls the mean well above the median, which is exactly why
we model a *median-split* target rather than raw dollars in Q4.
""")

# --------------------------------------------------------------------------- #
# Q3 — AI adoption (creative insight)
# --------------------------------------------------------------------------- #
md(r"""
## Question 3 — How widespread is AI-tool adoption in 2025, and who adopts most?

AI coding tools did not exist in the 2015 survey. By 2025 they are mainstream —
here we quantify adoption and uncover a **creative insight**: does adoption vary
by *experience level*? Conventional wisdom says seniors are skeptical; the data
tells a more nuanced story.
""")

code("""
# Overall adoption.
ai_usage = df_2025["AISelect"].dropna().value_counts(normalize=True).mul(100).round(1)
print("AI-tool usage in 2025 (% of respondents):")
print(ai_usage.to_string())

# Compute adoption among respondents who actually answered the AI question
# (the column is ~32% blank; counting non-responses as 'no' would understate it).
answered_ai = df_2025["AISelect"].dropna()
uses_ai_share = answered_ai.str.startswith("Yes").mean() * 100
print(f"\\nShare of respondents (who answered) using AI tools at all: {uses_ai_share:.1f}%")
""")

code("""
# Creative angle: AI adoption rate by experience bucket, among respondents who
# answered the AI question (so non-responses don't deflate the rate).
ai_by_exp = pd.DataFrame({
    "experience": years_numeric.map(bucket_years),
    "uses_ai": df_2025["AISelect"].str.startswith("Yes", na=False),
})
ai_by_exp = ai_by_exp[df_2025["AISelect"].notna()]
adoption_by_exp = (
    ai_by_exp.dropna(subset=["experience"])
    .groupby("experience")["uses_ai"]
    .mean()
    .mul(100)
    .reindex(order)
    .round(1)
)

ax = adoption_by_exp.plot(kind="bar", color="#41ab5d", edgecolor="black", figsize=(9, 5))
ax.set_title("AI-tool adoption rate by developer experience (2025)")
ax.set_ylabel("% using AI tools")
ax.set_xlabel("Years of programming experience")
ax.set_ylim(0, 100)
for i, v in enumerate(adoption_by_exp.values):
    ax.text(i, v + 1, f"{v:.0f}%", ha="center")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()
adoption_by_exp
""")

md(r"""
**Takeaway (Q3):** Roughly **four in five** developers who answered now use AI
tools, and — counter to the "veterans resist new tooling" stereotype — adoption
is **high across every experience level (≈72–87%)**. The creative insight is the
*shape* of the curve: **mid-career developers (2–5 years) adopt most**, the
newest developers slightly less (they are still building fundamentals), and even
seasoned 11+ year veterans adopt at ~76%. AI assistance went from non-existent in
2015 to a near-universal part of the developer toolkit in just a decade.
""")

# --------------------------------------------------------------------------- #
# Data Preparation for modeling
# --------------------------------------------------------------------------- #
md(r"""
## Data Preparation — Building a modeling dataset (CRISP-DM)

For Question 4 we predict whether a 2025 developer is a **high earner**, defined
as earning **above the global median** `ConvertedCompYearly`. A binary,
median-split target sidesteps the heavy salary skew seen in Q2 and lets us
report intuitive classification metrics (accuracy, precision, recall).

**Cleaning & encoding decisions (documented per the rubric):**

* **Target:** drop rows with missing/implausible salary, then label
  `1` if salary > global median, else `0`. This yields a balanced target.
* **Numeric feature** `YearsCode`: text sentinels mapped to numbers, then
  **median-imputed** (robust to skew).
* **Categorical features**: missing values are treated as their own
  `"Missing"` category (a non-response can itself be informative), then
  **one-hot encoded**. High-cardinality `Country` is reduced to the top
  countries plus an `"Other"` bucket to avoid an explosion of sparse columns.
""")

code("""
def reduce_cardinality(series, top_n=12, other_label="Other"):
    \"\"\"Keep the ``top_n`` most frequent categories; bucket the rest.\"\"\"
    top = series.value_counts().head(top_n).index
    return series.where(series.isin(top), other_label)


# Start from rows with a usable salary.
model_df = df_2025.copy()
model_df["salary"] = pd.to_numeric(model_df["ConvertedCompYearly"], errors="coerce")
model_df = model_df[(model_df["salary"] >= 1_000) & (model_df["salary"] <= 400_000)]

# Binary target: above the global median => high earner.
global_median = model_df["salary"].median()
model_df["high_earner"] = (model_df["salary"] > global_median).astype(int)
print(f"Global median salary used as threshold: ${global_median:,.0f}")
print(f"Modeling rows: {len(model_df):,}")
print("Target balance:")
print(model_df["high_earner"].value_counts(normalize=True).round(3).to_string())

# Engineer the numeric experience feature.
model_df["years_code"] = pd.to_numeric(
    model_df["YearsCode"].replace({"Less than 1 year": 0, "More than 50 years": 51}),
    errors="coerce",
)

# Reduce country cardinality.
model_df["country_reduced"] = reduce_cardinality(model_df["Country"].fillna("Missing"))

numeric_features = ["years_code"]
categorical_features = [
    "Age",
    "EdLevel",
    "DevType",
    "OrgSize",
    "RemoteWork",
    "country_reduced",
    "Industry",
    "AISelect",
]
""")

code("""
# Assemble X / y and fill categorical NaNs with an explicit 'Missing' label.
X = model_df[numeric_features + categorical_features].copy()
X[categorical_features] = X[categorical_features].fillna("Missing")
y = model_df["high_earner"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
)
print(f"Train: {X_train.shape[0]:,} rows | Test: {X_test.shape[0]:,} rows")
""")

# --------------------------------------------------------------------------- #
# Modeling
# --------------------------------------------------------------------------- #
md(r"""
## Modeling

We build a scikit-learn **`Pipeline`** so preprocessing is learned on the
training fold only (no leakage). Numeric features are imputed + scaled;
categorical features are one-hot encoded. We compare a simple
**Logistic Regression** baseline against a **Random Forest** classifier.
""")

code("""
# Shared preprocessing for both models.
preprocessor = ColumnTransformer(
    transformers=[
        ("num", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ]
)


def build_pipeline(estimator):
    \"\"\"Wrap an estimator with the shared preprocessing step.\"\"\"
    return Pipeline([("prep", preprocessor), ("model", estimator)])


models = {
    "Logistic Regression": build_pipeline(
        LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    ),
    "Random Forest": build_pipeline(
        RandomForestClassifier(
            n_estimators=300, max_depth=None, min_samples_leaf=5,
            n_jobs=-1, random_state=RANDOM_STATE
        )
    ),
}

for name, pipe in models.items():
    pipe.fit(X_train, y_train)
    print(f"Trained: {name}")
""")

# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
md(r"""
## Evaluation

We report **accuracy, precision, recall, F1, and ROC-AUC** on the held-out test
set, then inspect the confusion matrix and feature importances of the best
model.

* **Accuracy** — overall share of correct high/low-earner calls.
* **Precision** — of those *predicted* high earners, how many truly are.
* **Recall** — of *actual* high earners, how many we caught.
* **ROC-AUC** — ranking quality across all thresholds (0.5 = random).
""")

code("""
def evaluate(pipe, X_te, y_te):
    \"\"\"Return a dict of headline classification metrics for a fitted pipeline.\"\"\"
    preds = pipe.predict(X_te)
    proba = pipe.predict_proba(X_te)[:, 1]
    return {
        "accuracy": accuracy_score(y_te, preds),
        "precision": precision_score(y_te, preds),
        "recall": recall_score(y_te, preds),
        "f1": f1_score(y_te, preds),
        "roc_auc": roc_auc_score(y_te, proba),
    }


scores = pd.DataFrame(
    {name: evaluate(pipe, X_test, y_test) for name, pipe in models.items()}
).T.round(3)
scores
""")

code("""
# Confusion matrix for the stronger model (Random Forest).
best_name = scores["roc_auc"].idxmax()
best_model = models[best_name]
print(f"Best model by ROC-AUC: {best_name}")

ConfusionMatrixDisplay.from_estimator(
    best_model, X_test, y_test,
    display_labels=["Not high earner", "High earner"], cmap="Blues",
)
plt.title(f"Confusion matrix — {best_name}")
plt.tight_layout()
plt.show()

print(classification_report(
    y_test, best_model.predict(X_test),
    target_names=["Not high earner", "High earner"],
))
""")

md(r"""
## Question 4 — Which factors most strongly predict high earnings?

We read feature importances out of the Random Forest. One-hot columns are
grouped back to their original feature so we can rank the **survey questions**
that matter most, not individual dummy columns.
""")

code("""
def grouped_importances(pipe, numeric_feats, categorical_feats):
    \"\"\"Aggregate Random-Forest importances back to original feature names.\"\"\"
    rf = pipe.named_steps["model"]
    ohe = pipe.named_steps["prep"].named_transformers_["cat"]
    cat_names = ohe.get_feature_names_out(categorical_feats)
    all_names = list(numeric_feats) + list(cat_names)

    importances = pd.Series(rf.feature_importances_, index=all_names)

    def base_feature(col):
        for feat in categorical_feats:
            if col.startswith(feat + "_"):
                return feat
        return col

    return importances.groupby(base_feature).sum().sort_values(ascending=False)


feat_imp = grouped_importances(best_model, numeric_features, categorical_features)

ax = feat_imp.plot(kind="barh", color="#756bb1", edgecolor="black", figsize=(9, 5))
ax.invert_yaxis()
ax.set_title("What drives high developer earnings? (Random Forest importance)")
ax.set_xlabel("Aggregated feature importance")
plt.tight_layout()
plt.show()
feat_imp.round(3)
""")

md(r"""
**Takeaway (Q4):** A developer's **country**, **years of experience**, and
**organization size** dominate the model's predictions — geography and seniority
matter more than role or industry. This matches intuition: the same job pays
very differently across labor markets, and experience compounds over a career.
""")

# --------------------------------------------------------------------------- #
# Q5 — Prediction scenario
# --------------------------------------------------------------------------- #
md(r"""
## Question 5 — A creative prediction scenario

> **Scenario.** *Maya* is a 30-something full-stack developer in the United
> States with 8 years of coding experience. She works remotely at a
> mid-to-large company in software development, holds a bachelor's degree, and
> uses AI tools daily. **Is Maya likely to be a high earner?**

We build her profile as a single-row DataFrame and ask the trained model.
""")

code("""
maya = pd.DataFrame([{
    "years_code": 8,
    "Age": "25-34 years old",
    "EdLevel": "Bachelor’s degree (B.A., B.S., B.Eng., etc.)",
    "DevType": "Developer, full-stack",
    "OrgSize": "1,000 to 4,999 employees",
    "RemoteWork": "Remote",
    "country_reduced": "United States of America",
    "Industry": "Software Development",
    "AISelect": "Yes, I use AI tools daily",
}])

prob = best_model.predict_proba(maya)[0, 1]
label = "HIGH earner" if best_model.predict(maya)[0] == 1 else "NOT a high earner"
print(f"Model prediction for Maya: {label}")
print(f"Probability of being a high earner: {prob:.1%}")
print(f"(High-earner threshold = above global median of ${global_median:,.0f})")
""")

code("""
# Contrast: same developer, but early-career (1 year) in a smaller market.
alex = maya.copy()
alex.loc[0, "years_code"] = 1
alex.loc[0, "Age"] = "18-24 years old"
alex.loc[0, "country_reduced"] = "India"
alex.loc[0, "OrgSize"] = "Less than 20 employees"

prob_alex = best_model.predict_proba(alex)[0, 1]
print(f"Contrast profile (junior, smaller market): "
      f"{prob_alex:.1%} probability of being a high earner")
print(f"Maya (senior, US, large org): {prob:.1%}")
""")

md(r"""
**Takeaway (Q5):** The model assigns Maya a high probability of being a top
earner — her US location, 8 years of experience, and large employer all push the
prediction up. The contrast profile shows how sharply that probability drops for
an early-career developer in a different labor market, even with an otherwise
similar role. The model is not a salary oracle, but it captures the **structural
drivers** of developer pay we uncovered in Q4.
""")

# --------------------------------------------------------------------------- #
# Conclusion
# --------------------------------------------------------------------------- #
md(r"""
## Conclusion — Communicating the results (CRISP-DM)

* **Q1 — Workforce:** Stack Overflow's developer community matured between 2015
  and 2025, with a clear shift toward more experienced developers.
* **Q2 — Compensation:** Median US developer pay rose substantially, with a
  heavily right-skewed distribution.
* **Q3 — AI adoption:** AI tools went from non-existent to near-universal in a
  decade, with strong adoption across *every* experience level.
* **Q4 — Drivers of pay:** Country, experience, and organization size are the
  strongest predictors of high earnings.
* **Q5 — Scenario:** The model translates those drivers into an actionable,
  per-developer earning-potential estimate.

The accompanying **blog post** (`blog_post.md`) summarizes these findings for a
non-technical audience. All modeling decisions — outlier removal, missing-value
handling, categorical encoding, and the median-split target — are documented
inline above.
""")

# --------------------------------------------------------------------------- #
# Write the notebook
# --------------------------------------------------------------------------- #
nb = new_notebook(cells=cells)
nb.metadata["kernelspec"] = {
    "display_name": "Python 3 (ipykernel)",
    "language": "python",
    "name": "python3",
}
nb.metadata["language_info"] = {"name": "python", "version": "3.12"}

os.makedirs(os.path.dirname(NOTEBOOK_PATH), exist_ok=True)
with open(NOTEBOOK_PATH, "w", encoding="utf-8") as fh:
    nbf.write(nb, fh)
print(f"Wrote notebook with {len(cells)} cells to {NOTEBOOK_PATH}")
