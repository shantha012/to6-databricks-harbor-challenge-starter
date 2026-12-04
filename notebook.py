# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# dependencies = [
#   "shap==0.49.1",
# ]
# ///
# MAGIC %md
# MAGIC # The Harbor group's list
# MAGIC Follow CHALLENGE.md. These headings are a starting point; implement and check each stage yourself.
# MAGIC
# MAGIC Use the assigned serverless Python 3.12 environment. It supplies Spark, MLflow and scikit-learn.
# MAGIC Check the runtime, install SHAP, then restart Python before setup.

# COMMAND ----------

import sys

if sys.version_info[:2] != (3, 12):
    raise RuntimeError(f"Select the assigned serverless Python 3.12 environment, then rerun. Current: {sys.version}")

# COMMAND ----------

# MAGIC %pip install shap==0.49.1

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# Given browser setup
import hashlib
from pathlib import Path

INPUT_SCHEMA = "training.to6_challenge4_inputs"
CLOSED_TABLE = f"{INPUT_SCHEMA}.closed_returns"
NEW_TABLE = f"{INPUT_SCHEMA}.new_returns"
workspace_user = spark.sql("SELECT current_user() AS username").first()["username"]
EXPERIMENT = f"/Users/{workspace_user}/week-04-challenge"  # your MLflow experiment for this task
OUTPUT_SCHEMA = "training.to6_c4_" + hashlib.sha256(workspace_user.encode("utf-8")).hexdigest()[:12]  # if you save tables
# This notebook's own folder, found when the cell runs: no path is typed into this file, so none is pushed.
_notebook_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
TASK_ROOT = Path("/Workspace" + _notebook_path).parent
OUTPUTS = TASK_ROOT / "outputs"  # your exports go here
print({"closed": CLOSED_TABLE, "new": NEW_TABLE, "output_schema": OUTPUT_SCHEMA,
       "outputs": "outputs/ beside this notebook"})

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Know the group's result
# MAGIC See CHALLENGE.md, outcome 1, and rule 4.

# COMMAND ----------

# DBTITLE 1,Know the group's result: label, counts, baseline
# 1. Know the group's result (CHALLENGE.md outcome 1, rule 4, rule 5)
#
# What the label records:
# The label is the column the model learns to predict. Here it is exam_result in closed_returns:
# the group's recorded result for a return's examination, written to its case records when the
# examination closes.
#   'change'    -> 1 (positive class): the closed examination changed the tax as filed
#   'no change' -> 0: the closed examination left the return as filed
#   empty       -> no label: the examination had not closed when the extract was made, so the
#                  row is neither outcome and is excluded from training and evaluation (rule 4).
# The label is an examination outcome, never a finding about a taxpayer (rule 8).
import pandas as pd

# Pinned input versions (Catalog Explorer > History); record these under "Files and limits".
CLOSED_VERSION = 34
NEW_VERSION = 13
closed_sdf = spark.read.option("versionAsOf", CLOSED_VERSION).table(CLOSED_TABLE)
new_sdf = spark.read.option("versionAsOf", NEW_VERSION).table(NEW_TABLE)

# Fixed input row order so every replay sees the same rows in the same order.
closed = closed_sdf.toPandas().sort_values("return_id", kind="mergesort").reset_index(drop=True)
new = new_sdf.toPandas().sort_values("return_id", kind="mergesort").reset_index(drop=True)
assert closed["return_id"].is_unique and new["return_id"].is_unique
assert len(new) == 500, len(new)

# Normalise empty strings to missing, then check no unexpected label values exist.
LABEL_MAP = {"change": 1, "no change": 0}
result = closed["exam_result"].map(
    lambda v: None if v is None or (isinstance(v, str) and v.strip() == "") else v
)
unexpected = sorted(set(result.dropna()) - set(LABEL_MAP))
assert not unexpected, f"Unexpected exam_result values: {unexpected}"

closed["is_closed"] = result.notna()
closed["label"] = result.map(LABEL_MAP).astype("Int64")  # <NA> where the examination had not closed

# Count the label's values before training anything.
label_counts = pd.crosstab(
    closed["tax_year"], result.fillna("empty (not closed)"), margins=True, margins_name="total"
)
print("exam_result counts by tax year (all closed_returns rows):")
display(label_counts.reset_index())

# Eligible rows = closed results only. Learn 2020-2022, judge 2023 (rule 5).
eligible = closed[closed["is_closed"]].copy()
eligible["label"] = eligible["label"].astype(int)
train_df = eligible[eligible["tax_year"].between(2020, 2022)]
holdout_df = eligible[eligible["tax_year"] == 2023]
assert len(train_df) and len(holdout_df)

# Baseline: the majority class learned on 2020-2022 only, its accuracy measured on 2023.
majority_class = int(train_df["label"].value_counts().idxmax())
BASELINE_ACCURACY = float((holdout_df["label"] == majority_class).mean())
majority_name = {v: k for k, v in LABEL_MAP.items()}[majority_class]

baseline_check = pd.DataFrame([
    {"step": "learn majority class", "tax_years": "2020-2022",
     "eligible_rows": len(train_df), "change_1": int(train_df["label"].sum()),
     "no_change_0": int((train_df["label"] == 0).sum()),
     "majority_class": majority_name, "accuracy": None},
    {"step": "measure baseline accuracy", "tax_years": "2023",
     "eligible_rows": len(holdout_df), "change_1": int(holdout_df["label"].sum()),
     "no_change_0": int((holdout_df["label"] == 0).sum()),
     "majority_class": majority_name, "accuracy": round(BASELINE_ACCURACY, 4)},
])
print("Baseline check (for the report's check table):")
display(baseline_check)
print(
    f"Baseline: always predict '{majority_name}', learned from {len(train_df)} closed-result returns "
    f"of tax years 2020-2022; accuracy {BASELINE_ACCURACY:.4f} on the {len(holdout_df)} closed-result "
    f"2023 returns. Every candidate must beat this accuracy on the same 2023 returns."
)




# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Choose what the model may learn from
# MAGIC See CHALLENGE.md, outcome 2, and rules 1 to 3.

# COMMAND ----------

# DBTITLE 1,Choose what the model may learn from: features, exclusions, missing amounts
# 2. Choose what the model may learn from (CHALLENGE.md outcome 2, rules 1 to 3)
# Every kept feature exists on the filed return (or in the group's records before it is filed),
# so it is known when a new return is scored, before anyone selects it (rule 1).
import numpy as np

FEATURE_SPEC = pd.DataFrame([
    {"feature": "wages_amt", "source_field": "wages_amt (Form 1040 body)",
     "reason": "size of reported wage income", "timing": "on the return, when filed"},
    {"feature": "wages_prior_year_amt", "source_field": "wages_amt on the previous year's Form 1040",
     "reason": "lets the model compare this year's wages with last year's", "timing": "previous year's return, filed before this one"},
    {"feature": "agi_amt", "source_field": "agi_amt (Form 1040 body)",
     "reason": "total income after adjustments; gap to wages shows other income", "timing": "on the return, when filed"},
    {"feature": "deduction_amt", "source_field": "deduction_amt (Form 1040 body)",
     "reason": "standard or itemized deduction claimed", "timing": "on the return, when filed"},
    {"feature": "total_tax_amt", "source_field": "total_tax_amt (Form 1040 body)",
     "reason": "tax reported; 0 is a real reported amount", "timing": "on the return, when filed"},
    {"feature": "withholding_amt", "source_field": "withholding_amt (Form 1040 body)",
     "reason": "tax withheld against tax reported; empty filled with 0 only together with the flag below", "timing": "on the return, when filed"},
    {"feature": "withholding_missing", "source_field": "withholding_amt is empty",
     "reason": "keeps 'no amount in the extract' different from a true 0 withheld", "timing": "on the return, when filed"},
    {"feature": "prior_year_amended", "source_field": "prior_year_amended (group's filing records)",
     "reason": "filer amended last year's return", "timing": "group's records, before this year's return is filed"},
])
FEATURES = FEATURE_SPEC["feature"].tolist()
print("Features kept: source field, reason, timing")
display(FEATURE_SPEC)

LEFT_OUT = {
    "return_id": "identifies the return",
    "tax_year": "defines the train/judge/list split; 2024 lies outside the years learned",
    "filer_zip": "identifies where the filer lives (rule 2)",
    "posted_adjustment_amt": "written when a case closes, after selection (rule 1); always 0 for new returns",
    "synthetic_group": "for the group question only, never a feature (rule 3)",
    "exam_result": "the label itself",
}
print("Left out: " + "; ".join(f"{c} ({why})" for c, why in LEFT_OUT.items()))

AMOUNT_COLS = ["wages_amt", "wages_prior_year_amt", "agi_amt", "deduction_amt", "total_tax_amt", "withholding_amt"]


def make_features(df):
    """Build the model inputs. A fixed fill value (0) plus a missing flag: nothing is fitted to the
    data, so no 2023 or 2024 information enters this step, and a missing amount stays different
    from a true zero through withholding_missing."""
    X = pd.DataFrame(index=df.index)
    for c in AMOUNT_COLS:
        X[c] = df[c].astype(float)
    X["withholding_missing"] = df["withholding_amt"].isna().astype(int)
    X["withholding_amt"] = X["withholding_amt"].fillna(0.0)
    X["prior_year_amended"] = df["prior_year_amended"].astype(int)
    X = X[FEATURES]
    # Only withholding_amt may be empty in these extracts; stop if another amount is.
    assert not X.isna().any().any(), X.columns[X.isna().any()].tolist()
    assert not set(LEFT_OUT) & set(X.columns)
    return X


X_train, y_train = make_features(train_df), train_df["label"].to_numpy()
X_holdout, y_holdout = make_features(holdout_df), holdout_df["label"].to_numpy()
X_new = make_features(new)

# Check that a missing amount and a true zero stay different.
missing_check = pd.DataFrame([
    {"rows": name, "n": len(df),
     "withholding_empty": int(df["withholding_amt"].isna().sum()),
     "withholding_true_zero": int((df["withholding_amt"] == 0).sum()),
     "flag_1_after": int(X["withholding_missing"].sum()),
     "zero_with_flag_0_after": int(((X["withholding_amt"] == 0) & (X["withholding_missing"] == 0)).sum())}
    for name, df, X in [("train 2020-2022", train_df, X_train), ("holdout 2023", holdout_df, X_holdout), ("new 2024", new, X_new)]
])
assert (missing_check["withholding_empty"] == missing_check["flag_1_after"]).all()
assert (missing_check["withholding_true_zero"] == missing_check["zero_with_flag_0_after"]).all()
print("Empty vs true-zero withholding, before and after building features:")
display(missing_check)
print({"X_train": X_train.shape, "X_holdout": X_holdout.shape, "X_new": X_new.shape})


# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Train and record two candidates
# MAGIC See CHALLENGE.md, outcome 3, and rules 5 and 6.
# MAGIC Record each candidate as its own run in `EXPERIMENT`. Call the helper below after logging both final runs' metrics.

# COMMAND ----------

# Your work here.

# COMMAND ----------

# Given: export just this execution's two MLflow runs. Call after both are finished.
import mlflow
import pandas as pd


def export_candidate_runs(first_run_id, second_run_id):
    experiment = mlflow.get_experiment_by_name(EXPERIMENT)
    if experiment is None or first_run_id == second_run_id:
        raise ValueError("Use two distinct finished runs from this experiment.")
    rows = []
    for run_id in (first_run_id, second_run_id):
        run = mlflow.get_run(run_id)
        if run.info.status != "FINISHED" or run.info.experiment_id != experiment.experiment_id:
            raise ValueError("A candidate run is unfinished or belongs to another experiment.")
        row = {"run_id": run_id, "run_name": run.data.tags.get("mlflow.runName")}
        row.update({f"params.{k}": v for k, v in run.data.params.items()})
        row.update({f"metrics.{k}": v for k, v in run.data.metrics.items()})
        rows.append(row)
    OUTPUTS.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUTS / "runs.csv", index=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Set the group's list
# MAGIC See CHALLENGE.md, outcome 4, and rule 7.

# COMMAND ----------

# Your work here.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Make the list defensible
# MAGIC See CHALLENGE.md, outcome 5, and rules 3 and 8.
# MAGIC The given cell below shows each feature’s contribution for one return, for either model type: call
# MAGIC `pushes(model, X_train, X_return)` with your chosen model (or its pipeline), the training rows
# MAGIC it learned from, and a one-row table for the return. Read the unit it prints before you
# MAGIC write a number: a logistic regression's pushes are in log-odds, a tree's in score.
# MAGIC
# MAGIC For example, if your 2024 feature table is indexed by return ID, take the top return
# MAGIC from your final list and pass `X_2024.loc[[top_return_id], X_train.columns]` as the one-row
# MAGIC input. Use the same feature columns and order as during training.
# MAGIC
# MAGIC SHAP comes from the `%pip install shap` cell at the top. Each call prints a line that starts
# MAGIC "Background dataset has … Subsampling to 100": it is normal.

# COMMAND ----------

# Given: each feature's push on one return's output, from SHAP, for a logistic regression or a tree.
import pandas as pd

try:
    import shap
except ImportError:
    raise ImportError("Run the pinned %pip install cell at the top, then the restartPython cell. "
                      "Rerun setup and your model cells before this cell.")


def pushes(model, X_train: pd.DataFrame, X_return: pd.DataFrame, *, change_label=None) -> pd.DataFrame:
    """How far each feature moved X_return's output from that of a return with average values.

    model: a fitted LogisticRegression or DecisionTreeClassifier, or a Pipeline ending in one.
    X_train: the training features. X_return: one row with the same columns in the same order.
    A pipeline must preserve the feature names and order (for example, a StandardScaler).
    For a different label encoding, pass the fitted class that means change as change_label.
    """
    if len(X_return) != 1 or not X_return.columns.equals(X_train.columns):
        raise ValueError("Supply one return with the training features in the same order.")
    steps = getattr(model, "steps", None)
    estimator = steps[-1][1] if steps else model
    classes = list(estimator.classes_)
    if change_label is None:
        change_label = "change" if "change" in classes else 1
    if len(classes) != 2 or change_label not in classes:
        raise ValueError("Supply a binary classifier and set change_label to the class that means change.")
    change_index = classes.index(change_label)

    background, row = X_train, X_return
    if steps and len(steps) > 1:
        preprocessing = model[:-1]
        if (not hasattr(preprocessing, "get_feature_names_out")
                or list(preprocessing.get_feature_names_out()) != list(X_train.columns)):
            raise ValueError("For transformed features, call pushes with the final estimator and the "
                             "transformed training and return DataFrames, labelled with their output features.")
        background = preprocessing.transform(X_train)
        row = preprocessing.transform(X_return)

    if hasattr(estimator, "coef_"):
        # Binary logistic coefficients explain classes_[1]; the other class has opposite log-odds.
        values, unit = shap.LinearExplainer(estimator, background).shap_values(row), "log-odds"
        if change_index == 0:
            values = -values
    else:
        values, unit = shap.TreeExplainer(estimator, background).shap_values(row), "score"
        if isinstance(values, list):
            values = values[change_index]
        else:
            values = values[..., change_index]
    table = pd.DataFrame({"feature": list(X_train.columns), "value": X_return.iloc[0].tolist(),
                          "push": [round(float(v), 3) for v in values[0]]})
    print(f"Pushes in {unit}, largest first. A push is evidence of what moved the score, never a finding.")
    return table.reindex(table["push"].abs().sort_values(ascending=False).index).reset_index(drop=True)

# COMMAND ----------

# Your work here.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Two tasks: trained model or prompting; the report and the exports
# MAGIC See CHALLENGE.md, outcome 6, and "What to submit and how it is checked".
# MAGIC For each task, write your choice, your reasons and who checks the output in SUBMISSION.md:
# MAGIC - the cover-sheet summary;
# MAGIC - letters about paying over time, each sent to one of three teams.
# MAGIC
# MAGIC Write SUBMISSION.md beside this notebook and the exports under `OUTPUTS`, at the root of your fork's Git folder.

# COMMAND ----------

# Your work here.