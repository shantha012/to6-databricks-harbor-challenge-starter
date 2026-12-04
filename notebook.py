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

# DBTITLE 1,Train and record two candidates as MLflow runs
# 3. Train and record two candidates (CHALLENGE.md outcome 3, rules 5 and 6)
# Both learn from 2020-2022 only (X_train); 2023 (X_holdout) is used only to judge them.
# Final flags follow rule 7: 4 returns for every 100 scored, ties broken by return_id.
# PROVISIONAL: the flags below use the capacity cutoff. Revisit after outcome 4, set
# SELECTION_POLICY / a stricter cutoff there, and rerun this cell so the logged metrics
# match the final 2023 flags.
import mlflow
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
CAPACITY_PER_100 = 4
TIE_RULE = "score descending, then return_id ascending"
SELECTION_POLICY = "capacity"  # change in outcome 4 if you choose a stricter cutoff

mlflow.autolog(disable=True)  # only the two runs below are recorded
mlflow.set_experiment(EXPERIMENT)


def select_by_capacity(return_ids, scores, per_100=CAPACITY_PER_100):
    """Flag the top per_100 of every 100 scored returns. Order: score desc, then return_id asc,
    so returns sharing the score at the cut are chosen by return_id and the list never exceeds
    capacity. Returns the flags plus the numbers for the check table."""
    ids = np.asarray(return_ids)
    scores = np.asarray(scores, dtype=float)
    n = len(scores)
    capacity = n * per_100 // 100
    order = np.lexsort((ids, -scores))  # last key is primary: -score, then return_id
    cutoff = float(scores[order[capacity - 1]])  # score of the capacity-th return
    selected = np.zeros(n, dtype=int)
    selected[order[:capacity]] = 1
    check = {"batch_size": n, "capacity": capacity, "capacity_cutoff_score": cutoff,
             "n_above_cutoff": int((scores > cutoff).sum()), "n_equal_cutoff": int((scores == cutoff).sum()),
             "n_flagged": int(selected.sum())}
    assert check["n_flagged"] <= capacity
    return selected, check


CANDIDATE_SPECS = {
    "logistic_regression": {
        "model": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED)),
        "params": {"model_type": "LogisticRegression (StandardScaler pipeline)", "C": 1.0, "max_iter": 1000},
    },
    "decision_tree": {
        "model": DecisionTreeClassifier(max_depth=4, min_samples_leaf=40, random_state=SEED),
        "params": {"model_type": "DecisionTreeClassifier", "max_depth": 4, "min_samples_leaf": 40},
    },
}

candidates = {}
holdout_ids = holdout_df["return_id"].to_numpy()
for run_name, spec in CANDIDATE_SPECS.items():
    model = spec["model"].fit(X_train, y_train)  # 2020-2022 only
    change_score = model.predict_proba(X_holdout)[:, 1]  # positive class = change
    selected, check = select_by_capacity(holdout_ids, change_score)
    tn, fp, fn, tp = confusion_matrix(y_holdout, selected, labels=[0, 1]).ravel()
    metrics = {
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "accuracy": accuracy_score(y_holdout, selected),
        "baseline_accuracy": BASELINE_ACCURACY,
        "roc_auc": roc_auc_score(y_holdout, change_score),
        "average_precision": average_precision_score(y_holdout, change_score),
        "capacity_cutoff_score": check["capacity_cutoff_score"],
        "n_flagged": check["n_flagged"],
    }
    params = {
        **spec["params"], "random_state": SEED,
        "features": ",".join(FEATURES),
        "train_years": "2020-2022", "train_rows": len(X_train),
        "eval_year": "2023", "eval_rows": len(X_holdout),
        "label": "exam_result: change=1, no change=0, empty excluded",
        "measure": "confusion counts, precision, recall of final 2023 flags; accuracy vs majority baseline",
        "selection_policy": SELECTION_POLICY, "capacity_per_100": CAPACITY_PER_100, "tie_rule": TIE_RULE,
        "closed_returns_version": CLOSED_VERSION, "new_returns_version": NEW_VERSION,
        "sklearn_version": sklearn.__version__,
    }
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(params)
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
    candidates[run_name] = {"model": model, "run_id": run.info.run_id, "change_score": change_score,
                            "selected": selected, "check": check}
    print(f"{run_name}: run_id={run.info.run_id}")

# Check table rows for the report (2023 holdout, each candidate).
holdout_check = pd.DataFrame([{"candidate": k, "batch": "2023 holdout", **v["check"]} for k, v in candidates.items()])
display(holdout_check)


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

# DBTITLE 1,Compare candidates from the runs and export runs.csv
# Compare the two candidates from what the runs recorded, beside the baseline, then export.
# Rerun this cell after outcome 4 changes the final flags.
lr_run_id = candidates["logistic_regression"]["run_id"]
tree_run_id = candidates["decision_tree"]["run_id"]

SHOW = ["tn", "fp", "fn", "tp", "precision", "recall", "accuracy", "baseline_accuracy",
        "roc_auc", "average_precision", "capacity_cutoff_score", "n_flagged"]
recorded = []
for run_id in (lr_run_id, tree_run_id):
    run = mlflow.get_run(run_id)  # read back from MLflow, not from local variables
    recorded.append({"run_name": run.data.tags.get("mlflow.runName"), "run_id": run_id,
                     "model_type": run.data.params.get("model_type"),
                     **{m: run.data.metrics.get(m) for m in SHOW}})
run_comparison = pd.DataFrame(recorded)
run_comparison["beats_baseline_accuracy"] = run_comparison["accuracy"] > run_comparison["baseline_accuracy"]
print(f"Baseline to beat: {BASELINE_ACCURACY:.4f} (always 'no change', learned 2020-2022, measured on 1,000 closed 2023 returns)")
display(run_comparison)

# The recorded counts must agree with the flags held in memory.
for name, c in candidates.items():
    row = run_comparison.set_index("run_name").loc[name]
    assert int(row["tp"]) == int(((c["selected"] == 1) & (y_holdout == 1)).sum())
    assert int(row["tp"] + row["fp"]) == int(c["selected"].sum())

export_candidate_runs(lr_run_id, tree_run_id)
runs_csv = pd.read_csv(OUTPUTS / "runs.csv")
assert len(runs_csv) == 2
assert {f"metrics.{m}" for m in ["tn", "fp", "fn", "tp", "precision", "recall"]} <= set(runs_csv.columns)
print("Wrote outputs/runs.csv:", runs_csv.shape)
display(runs_csv)


# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Set the group's list
# MAGIC See CHALLENGE.md, outcome 4, and rule 7.

# COMMAND ----------

# DBTITLE 1,Set the group's list: 2023 errors, cost sentence, choice, 2024 list
# 4. Set the group's list (CHALLENGE.md outcome 4, rule 7)

# (a) Each candidate's right and wrong predictions of both kinds on the closed 2023 returns,
#     from its final flags (capacity: 40 of 1,000, ties by return_id).
rows = []
for name, c in candidates.items():
    sel = c["selected"]
    tp = int(((sel == 1) & (y_holdout == 1)).sum()); fp = int(((sel == 1) & (y_holdout == 0)).sum())
    fn = int(((sel == 0) & (y_holdout == 1)).sum()); tn = int(((sel == 0) & (y_holdout == 0)).sum())
    rows.append({"candidate": name, "run_id": c["run_id"],
                 "tp (opened, changed)": tp, "fp (opened, no change)": fp,
                 "fn (not opened, would change)": fn, "tn (not opened, no change)": tn,
                 "precision": tp / (tp + fp) if tp + fp else 0.0, "recall": tp / (tp + fn) if tp + fn else 0.0})
    # Must agree with what the run recorded.
    m = mlflow.get_run(c["run_id"]).data.metrics
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (tp, fp, fn, tn), name
errors_2023 = pd.DataFrame(rows)
print("2023 closed-result returns (1,000), final flags:")
display(errors_2023)

# (b) Which mistake costs this group more, and why. DRAFT: rewrite in your own words; the
#     reasoning must be yours (CHALLENGE.md, "The decisions are yours").
COST_SENTENCE = (
    "For Harbor a missed change (false negative) costs more: the tax stays as filed and the yearly "
    "report counts it as missed, while a no-change examination costs about six examiner hours that "
    "sit inside the capacity the group already budgets, so we fill the capacity and pick the "
    "candidate that finds the most changes within it."
)
print("Which mistake costs more:", COST_SENTENCE)

# (c) Candidate and threshold that sentence points to, inside the capacity.
#     Missed changes weigh more -> most true changes found (highest recall) within the 40 slots;
#     precision breaks a tie. Threshold = the capacity cutoff (full list, never more than capacity).
CHOSEN = errors_2023.sort_values(["recall", "precision"], ascending=False).iloc[0]["candidate"]
chosen = candidates[CHOSEN]
CHOSEN_RUN_ID = chosen["run_id"]
print(f"Chosen candidate: {CHOSEN} (run {CHOSEN_RUN_ID}); threshold: capacity cutoff "
      f"{chosen['check']['capacity_cutoff_score']:.6f} on 2023, {TIE_RULE}")

# Evidence for the choice: what a shorter (stricter) list would change on 2023 for the chosen model.
h_order = np.lexsort((holdout_ids, -chosen["change_score"]))
stricter = []
for k in [10, 20, 30, chosen["check"]["capacity"]]:
    top = np.zeros(len(h_order), dtype=int); top[h_order[:k]] = 1
    tp = int(((top == 1) & (y_holdout == 1)).sum()); fp = k - tp
    stricter.append({"list_size": k, "cutoff_score": float(chosen["change_score"][h_order[k - 1]]),
                     "tp": tp, "fp (no-change exams)": fp, "fn (missed changes)": int(y_holdout.sum()) - tp,
                     "precision": tp / k, "recall": tp / int(y_holdout.sum())})
print("Chosen candidate on 2023 at shorter lists vs the full capacity:")
display(pd.DataFrame(stricter))

# (d) Score the 2024 returns with the chosen candidate and give the group its list.
new_ids = new["return_id"].to_numpy()
new_score = chosen["model"].predict_proba(X_new)[:, 1]
new_selected, new_check = select_by_capacity(new_ids, new_score)
assert new_check["capacity"] == 20 and new_check["n_flagged"] == 20

order_new = np.lexsort((new_ids, -new_score))  # score order with the tie rule
new_returns_list = pd.DataFrame({"return_id": new_ids[order_new], "change_score": new_score[order_new],
                                 "selected": new_selected[order_new]})
assert new_returns_list["selected"].iloc[:20].eq(1).all() and new_returns_list["selected"].iloc[20:].eq(0).all()

# Exports, written directly from the arrays used to evaluate and serve, at full precision.
OUTPUTS.mkdir(exist_ok=True)
new_returns_list.to_csv(OUTPUTS / "new_returns_list.csv", index=False, float_format="%.17g")
holdout_predictions = pd.concat([
    pd.DataFrame({"run_id": c["run_id"], "return_id": holdout_ids, "change_score": c["change_score"],
                  "selected": c["selected"], "actual_change": y_holdout})
    for c in candidates.values()], ignore_index=True)
holdout_predictions.to_csv(OUTPUTS / "holdout_predictions.csv", index=False, float_format="%.17g")

# Check table for the report: both candidates on 2023, the chosen one on 2024.
check_table = pd.concat([
    holdout_check,
    pd.DataFrame([{"candidate": CHOSEN, "batch": "2024 new returns", **new_check}]),
], ignore_index=True)
print("Check table (capacity cutoff, above / equal, flagged):")
display(check_table)

print(f"The group's 2024 list: {int(new_selected.sum())} of {len(new_ids)} returns, "
      f"in outputs/new_returns_list.csv (candidate run {CHOSEN_RUN_ID}).")
display(new_returns_list[new_returns_list["selected"] == 1])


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

# DBTITLE 1,Make the list defensible: top return pushes, groups A and B
# 5. Make the list defensible (CHALLENGE.md outcome 5, rules 3 and 8)

# (a) What moved the score of the return at the top of the 2024 list.
X_2024 = X_new.set_index(new["return_id"])
top_return_id = new_returns_list.iloc[0]["return_id"]
top_score = float(new_returns_list.iloc[0]["change_score"])
top_pushes = pushes(chosen["model"], X_train, X_2024.loc[[top_return_id], X_train.columns])
top_pushes["training_median"] = top_pushes["feature"].map(X_train.median())
print(f"Top 2024 return: {top_return_id}, change_score {top_score:.3f} (rank 1 of {len(new_returns_list)})")
display(top_pushes)

# (b) How much of group A's and group B's closed 2023 returns the chosen candidate's final flags take.
#     synthetic_group is used here only (rule 3); it was never a feature.
groups = holdout_df[["return_id", "synthetic_group", "label"]].copy()
groups["selected"] = chosen["selected"]
group_rates = (groups.groupby("synthetic_group")
               .apply(lambda d: pd.Series({
                   "closed_returns_scored": len(d),
                   "selected": int(d["selected"].sum()),
                   "selection_rate": d["selected"].mean(),
                   "actual_changes": int(d["label"].sum()),
                   "change_rate": d["label"].mean(),
                   "selected_and_changed": int((d["selected"] * d["label"]).sum()),
               }), include_groups=False)
               .reset_index())
group_rates["precision_in_group"] = group_rates["selected_and_changed"] / group_rates["selected"].where(group_rates["selected"] > 0)
group_rates["recall_in_group"] = group_rates["selected_and_changed"] / group_rates["actual_changes"].where(group_rates["actual_changes"] > 0)
assert group_rates["selected"].sum() == chosen["selected"].sum() and group_rates["closed_returns_scored"].sum() == len(holdout_df)

hi, lo = group_rates["selection_rate"].max(), group_rates["selection_rate"].min()
GAP_PP = 100 * (hi - lo)
print(f"Chosen candidate ({CHOSEN}, run {CHOSEN_RUN_ID}) on the 1,000 closed 2023 returns:")
display(group_rates)
for _, r in group_rates.iterrows():
    print(f"Group {r['synthetic_group']}: {int(r['selected'])} selected / {int(r['closed_returns_scored'])} closed-result returns "
          f"= {100 * r['selection_rate']:.1f}% (actual change rate {100 * r['change_rate']:.1f}%)")
print(f"Gap in selection rate: {GAP_PP:.1f} percentage points (higher minus lower).")
print("This comparison shows a difference, not its cause; it needs a reason before the list is used.")

# (c) DRAFTS for SUBMISSION.md, written from the outputs above. Rewrite in your own words.
TOP_RETURN_EXPLANATION = (
    f"{top_return_id} is first on the 2024 list (score {top_score:.2f}) mainly because its wages ($16,100) and "
    "adjusted gross income ($19,230) are far below a typical training return while its deduction ($48,530) is "
    "about twice the typical one; the filer having amended last year's return and reporting $0 total tax pushed "
    "the score up a little more. These pushes say only what moved the model's score, not that anything on the "
    "return is wrong, and whether to open the case is the examiner's decision."
)
GROUP_NOTE = (
    "Selection rates are close (A 28/663 = 4.2%, B 12/337 = 3.6%, gap 0.7 pp) and track the groups' actual change "
    "rates (9.8% vs 8.9%), but the list finds changes much better in A (20 of 28 selected changed; 20 of 65 changes "
    "found) than in B (3 of 12; 3 of 30). The model never saw synthetic_group, so the difference comes through the "
    "features or the 2020-2022 results it learned from; this comparison cannot say which, and with only 12 B "
    "selections it is noisy. It needs a reason before the list is relied on for group B."
)
print("\nTop return:", TOP_RETURN_EXPLANATION)
print("\nGroups A and B:", GROUP_NOTE)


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

# DBTITLE 1,Choose the technique for two tasks
# 6. Choose the technique for two tasks (CHALLENGE.md outcome 6)
# DRAFT reasons for SUBMISSION.md: rewrite in your own words; the choice must be yours.
TECHNIQUE_CHOICES = pd.DataFrame([
    {
        "task": "Cover-sheet summary",
        "choice": "Prompting",
        "labelled_data": "None: the group keeps no past summaries marked good or bad, so there is nothing to train "
                         "or to measure a trained model against.",
        "cost": "Build: low, a prompt over the case's own fields, no training set to create. Run: one call to an "
                "approved model inside the workspace per closed case; small at the group's volume.",
        "harm_if_wrong": "High: a summary that misstates a fact sits on the case record and can mislead a reviewer "
                         "or the taxpayer's later contact; the model may state things not in the file.",
        "data_handling": "Send only the fields the summary needs, only to a model approved for this data inside the "
                         "environment; never to an outside service.",
        "who_checks": "The examiner who worked the case reads, corrects and signs off every summary before it goes "
                      "on the cover sheet; the model only drafts.",
    },
    {
        "task": "Letters about paying over time, sent to one of three teams",
        "choice": "Trained model",
        "labelled_data": "6,000 past letters, each marked with the team that answered it: enough to train a text "
                         "classifier and to measure its accuracy per team on held-out letters before use.",
        "cost": "Build: low, a simple classifier (for example TF-IDF + logistic regression) trained once. Run: "
                "near zero for about 40 letters a week, and the letters stay inside the group's systems.",
        "harm_if_wrong": "Low and recoverable: a misrouted letter waits until the wrong team sends it on; the "
                         "taxpayer's answer is delayed, not lost or decided wrongly.",
        "data_handling": "Taxpayer letters never leave the environment; the model learns only from the group's own "
                         "labelled letters.",
        "who_checks": "The receiving team checks each letter as it arrives and sends on any that are not theirs; "
                      "the mail room reviews low-confidence letters and tracks the misroute rate.",
    },
])
pd.set_option("display.max_colwidth", None)
display(TECHNIQUE_CHOICES)
