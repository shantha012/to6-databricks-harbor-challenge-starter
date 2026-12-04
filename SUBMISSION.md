# Report to the Harbor examination group

Complete this file in Databricks, at the root of your public fork of the Harbor starter. Keep its README.md as the task's navigation page. Write for the group's
manager; name the notebook section or export that holds each number. To hand in, commit and
push this file, `notebook.py` and your exports in `outputs/` to your fork's `main`, then submit
your fork's base URL, `main` and the final commit SHA in Classroom
([START_HERE.md](START_HERE.md), step 4).

## The group's result

**What the label records.** The label is `exam_result` in `closed_returns`: the group's recorded
result of a return's examination, written to its case records when the examination closes.
`change` (coded 1, the class the model scores) means the closed examination changed the tax as
filed; `no change` (coded 0) means it closed with the return as filed. An empty `exam_result`
means the examination had not closed when the extract was made; it is neither outcome, so those
returns are left out of training and evaluation (rule 4). No other values occur. The label is an
examination outcome, never a finding about a taxpayer.

**Its counts before training** (notebook section 1, `closed_returns` version 34):

| Tax year | change | no change | empty (not closed) | Total |
|---|---|---|---|---|
| 2020 | 62 | 588 | 50 | 700 |
| 2021 | 77 | 573 | 50 | 700 |
| 2022 | 53 | 647 | 50 | 750 |
| 2023 | 95 | 905 | 60 | 1,060 |
| Total | 287 | 2,713 | 210 | 3,210 |

**The accuracy every candidate must beat: 0.905.** The baseline always predicts the majority
class, `no change`, learned from the 2,000 closed-result returns of tax years 2020 to 2022
(1,808 no change, 192 change).

**On which returns.** The baseline's accuracy was measured on the 1,000 closed-result returns of
tax year 2023 (905 no change, 95 change): 905 / 1,000 = 0.905. The 60 open 2023 returns are not
counted. Both candidates are judged on the same 1,000 returns. Because only 9.5% of them changed,
a model can reach this accuracy while finding no changes, so the candidates are also judged by
their counts, precision and recall below.

## What the model learns from

**Each feature kept** (notebook section 2, `FEATURE_SPEC`). Every one exists on the filed return,
or in the group's records before it is filed, so it is known when a new return is scored, before
anyone selects it (rule 1).

| Feature | Source field | Reason | Timing |
|---|---|---|---|
| `wages_amt` | `wages_amt`, Form 1040 body | size of reported wage income | on the return, when filed |
| `wages_prior_year_amt` | wages on the previous year's Form 1040 | lets the model compare this year's wages with last year's | previous year's return, filed before this one |
| `agi_amt` | `agi_amt`, Form 1040 body | total income after adjustments; its gap to wages shows other income | on the return, when filed |
| `deduction_amt` | `deduction_amt`, Form 1040 body | the standard or itemized deduction claimed | on the return, when filed |
| `total_tax_amt` | `total_tax_amt`, Form 1040 body | tax reported; 0 is a real reported amount | on the return, when filed |
| `withholding_amt` | `withholding_amt`, Form 1040 body | tax withheld, set against tax reported | on the return, when filed |
| `withholding_missing` | 1 where `withholding_amt` is empty, else 0 | keeps "no amount in the extract" apart from a true 0 withheld | on the return, when filed |
| `prior_year_amended` | `prior_year_amended`, group's filing records | the filer amended last year's return | group's records, before this year's return is filed |

**Columns left out:** `return_id` (identifies the return), `tax_year` (sets the train / judge /
list split; 2024 lies outside the years learned), `filer_zip` (where the filer lives, rule 2),
`posted_adjustment_amt` (written when a case closes, after selection, rule 1: all 285 closed
returns with a non-zero amount have `change`, and every 2024 return has 0), `synthetic_group`
(for the group question only, rule 3), `exam_result` (the label).

**How empty amounts were handled.** `withholding_amt` is the only amount that is ever empty: 157
of the 2,000 training returns, 100 of the 1,000 judged 2023 returns and 49 of the 500 new 2024
returns; true zeros are 92, 46 and 28. An empty amount is filled with 0 and marked 1 in
`withholding_missing`; a true zero keeps 0 with the flag at 0, so the model can tell them apart.
The fill value is fixed, not learned from the data, so no 2023 or 2024 information enters this
step. The notebook checks that every empty amount carries the flag and every true zero does not.
The difference matters: among closed returns, those with no withholding amount had `change` about
16% of the time, against about 9% for the rest.

## Two candidates, from the record


**The two runs** (MLflow experiment `week-04-challenge`; read back into `outputs/runs.csv` by the
notebook's export helper, notebook section 3):

- `logistic_regression`, run `5034346e3d8941ef8997aa05302fee8c`: `StandardScaler` +
  `LogisticRegression` (C = 1.0, max_iter = 1000).
- `decision_tree`, run `7a2fccb0bc2e463ea224fce87233eb51`: `DecisionTreeClassifier`
  (max_depth = 4, min_samples_leaf = 40).

**What each recorded.** Both runs record the same split and measure as parameters: trained on the
2,000 closed-result returns of 2020 to 2022, judged on the 1,000 closed-result returns of 2023; the
label coding (change = 1, no change = 0, empty excluded); the eight features; the selection policy
(capacity, 4 per 100) and tie rule (score descending, then `return_id` ascending); random_state 42;
the input versions (`closed_returns` 34, `new_returns` 13); and scikit-learn 1.7.2. As metrics, each
records the four counts, precision and recall of its final 2023 flags (40 of 1,000), its accuracy
with the baseline beside it, two threshold-free ranking measures (ROC AUC, average precision), the
capacity cutoff score and the number flagged.

**How they compare** (values as recorded in `outputs/runs.csv`):

| Run | TP | FP | FN | TN | Precision | Recall | Accuracy | Baseline | ROC AUC | Avg precision |
|---|---|---|---|---|---|---|---|---|---|---|
| logistic_regression | 23 | 17 | 72 | 888 | 0.575 | 0.242 | 0.911 | 0.905 | 0.815 | 0.412 |
| decision_tree | 20 | 20 | 75 | 885 | 0.500 | 0.211 | 0.905 | 0.905 | 0.795 | 0.354 |

With the same 40 flags, the logistic regression finds 3 more changes (23 against 20) and opens 3
fewer no-change returns (17 against 20), and it ranks returns better overall (ROC AUC 0.815 against
0.795; average precision 0.412 against 0.354). Only the logistic regression beats the baseline
accuracy of 0.905, and only narrowly (0.911); the tree equals it. Accuracy says little here, since
the baseline reaches 0.905 while finding no changes, so the counts, precision and recall decide the
choice in the next section. The tree also gives many returns the same score: 34 of its 2023 returns
share the score at the cut (0.481), so 24 of them are chosen by `return_id` alone, while the
logistic regression has a single return at its cut (0.375).

## Which error costs more for this group, and the list

**Which error costs more.** A missed change (false negative) costs Harbor more: the tax stays as
filed and the yearly report counts it as missed, while a no-change examination costs about six
examiner hours that already sit inside the budgeted capacity. So the group fills its capacity and
uses the candidate that finds the most changes within it.

**Each candidate on the 2023 returns** (1,000 closed-result returns, 95 changed, 40 flagged each;
notebook section 4, `errors_2023`):

| Candidate | TP: opened, changed | FP: opened, no change | FN: not opened, would change | TN: not opened, no change | Precision | Recall |
|---|---|---|---|---|---|---|
| logistic_regression | 23 | 17 | 72 | 888 | 0.575 | 0.242 |
| decision_tree | 20 | 20 | 75 | 885 | 0.500 | 0.211 |

**Candidate and threshold.** Because a missed change weighs more, the choice is the candidate with
the higher recall at the same capacity: `logistic_regression` (run
`5034346e3d8941ef8997aa05302fee8c`). It misses 72 changes against the tree's 75 and opens fewer
no-change returns (17 against 20). For the same reason the threshold is the full capacity cutoff.
A shorter list saves examiner hours but misses more changes, as the chosen model shows on 2023:

| List size | Cutoff score | TP | FP (no-change exams) | FN (missed changes) | Precision | Recall |
|---|---|---|---|---|---|---|
| 10 | 0.558 | 6 | 4 | 89 | 0.600 | 0.063 |
| 20 | 0.481 | 13 | 7 | 82 | 0.650 | 0.137 |
| 30 | 0.428 | 20 | 10 | 75 | 0.667 | 0.211 |
| 40 (capacity) | 0.375 | 23 | 17 | 72 | 0.575 | 0.242 |

Going from 30 to 40 returns costs 7 more no-change examinations (about 42 examiner hours) and
finds 3 more changes; under the sentence above those changes are worth the hours, so the list
uses the whole capacity.

**Capacity and ties.** Capacity is 4 for every 100 returns scored: 40 of the 1,000 judged 2023
returns and 20 of the 500 new 2024 returns. Returns are ranked by score, highest first; returns
that share a score are ordered by `return_id` (ascending), and only the first 40 (2023) or 20
(2024) are flagged, so the list never exceeds capacity. For the chosen candidate one return sits
at the cut in each year, so the tie rule decided no place on either list; for the tree on 2023, 34
returns share the cut score and 24 of them would be chosen by `return_id` alone. Capacity cutoff
scores: 0.3753 (2023) and 0.3909 (2024) for the chosen candidate; 0.4815 (2023) for the tree.

**The 2024 list** holds 20 of the 500 new returns, in `outputs/new_returns_list.csv`: all 500 in
score order with the 20 flagged (`selected` = 1) at the top, headed by `HN-2024-0429` (score
0.826). Every 2023 score and flag behind the counts above is in `outputs/holdout_predictions.csv`.

### Checks from the submitted notebook

Majority baseline (notebook section 1, cell "Know the group's result: label, counts, baseline",
`baseline_check`):

| Step | Tax years | Eligible (closed-result) rows | change | no change | Result |
|---|---|---|---|---|---|
| Learn the majority class | 2020-2022 | 2,000 | 192 | 1,808 | `no change` |
| Measure its accuracy | 2023 | 1,000 | 95 | 905 | 0.905 |

Capacity cutoffs (notebook section 4, cell "Set the group's list: 2023 errors, cost sentence,
choice, 2024 list", `check_table`):

| Candidate | Batch | Batch size | Capacity | Capacity cutoff score | Above cutoff | Equal to cutoff | Flagged |
|---|---|---|---|---|---|---|---|
| logistic_regression | 2023 holdout | 1,000 | 40 | 0.37529855 | 39 | 1 | 40 |
| decision_tree | 2023 holdout | 1,000 | 40 | 0.48148148 | 16 | 34 | 40 |
| logistic_regression (chosen) | 2024 new returns | 500 | 20 | 0.39085484 | 19 | 1 | 20 |

## Why a return is on the list

The top 2024 return, explained in two sentences an
examiner can read. Give its return ID as it appears in the new list. Refer to the model's
calculated contributions for that return and describe the main features and directions.

**Top 2024 return: `HN-2024-0429`** (rank 1 of 500 in `outputs/new_returns_list.csv`, score
0.826, chosen candidate `logistic_regression`).

HN-2024-0429 is first on the list mainly because its wages ($16,100) and adjusted gross income
($19,230) are far below a typical training return while its deduction ($48,530) is about twice the
typical one; the filer having amended last year's return and reporting $0 total tax pushed the
score up a little more. These pushes say only what moved the model's score, not that anything on
the return is wrong, and whether to open the case is the examiner's decision.

The model's calculated contributions for this return (notebook section 5, cell "Make the list
defensible: top return pushes, groups A and B", `pushes` from SHAP; unit: log-odds of `change`,
measured against the 2020-2022 training returns; every push raises the score except one):

| Feature | This return | Training median | Push (log-odds) | Direction |
|---|---|---|---|---|
| `wages_amt` | 16,100 | 55,215 | +1.337 | up: wages far below typical |
| `agi_amt` | 19,230 | 63,670 | +1.272 | up: income far below typical |
| `deduction_amt` | 48,530 | 23,330 | +1.109 | up: deduction about twice typical |
| `prior_year_amended` | 1 | 0 | +0.399 | up: last year's return was amended |
| `total_tax_amt` | 0 | 4,585 | +0.202 | up: no tax reported |
| `withholding_amt` | 1,700 | 5,435 | +0.103 | up: little tax withheld |
| `withholding_missing` | 0 | 0 | -0.060 | down: the amount is present |
| `wages_prior_year_amt` | 63,680 | 57,440 | +0.051 | up, slightly |

The three largest pushes, from wages, AGI and deduction, make up most of the total push (3.72 of
4.41 log-odds); the deduction is larger than the return's AGI.

## Groups A and B

**Selection by group** (chosen candidate `logistic_regression`, its final flags on the 1,000
closed-result 2023 returns; notebook section 5, cell "Make the list defensible: top return pushes,
groups A and B", `group_rates`; the flags are those in `outputs/holdout_predictions.csv`).
`synthetic_group` was used only for this comparison, never as a feature (rule 3).

| Group | Selected / eligible closed-result returns | Selection rate | Actual changes | Change rate | Selected that changed | Changes found |
|---|---|---|---|---|---|---|
| A | 28 / 663 | 4.2% | 65 | 9.8% | 20 of 28 (71%) | 20 of 65 (31%) |
| B | 12 / 337 | 3.6% | 30 | 8.9% | 3 of 12 (25%) | 3 of 30 (10%) |

**Gap in selection rate: 0.7 percentage points** (4.2% for A against 3.6% for B).

**What it tells the examiner.** The list takes a similar share of each group, and the small gap
runs the same way as the groups' actual change rates (9.8% against 8.9%). The larger gap is in how
well the list finds changes: 20 of group A's 28 selected returns changed, but only 3 of group B's
12, and the list found 31% of A's changes against 10% of B's. So a group B return on the list is
less likely to end in a change, and most of group B's changes are not on the list.

**What remains unknown.** The model never saw `synthetic_group`, so the difference must come
through the features or through the 2020-2022 results it learned from; this comparison cannot say
which. With only 12 group B selections and 30 group B changes, the precision and recall gaps are
noisy, and one year of results cannot show whether they persist. The comparison also cannot show
whether past selection, which decided which returns have results at all, treated the groups
differently. The gap needs a reason before the list is relied on for group B.

## Two tasks: trained model or prompting

Both choices are also recorded in notebook section 6, cell "Choose the technique for two tasks"
(`TECHNIQUE_CHOICES`).

### The cover-sheet summary

**Choice: prompting.**

- **Labelled data.** None: the group keeps no past summaries marked good or bad, so there is
  nothing to train a model on and nothing to measure a trained model against.
- **Cost.** To build: low, a prompt over the case's own fields, with no training set to create.
  To run: one call per closed case to a model approved for this data inside the environment,
  small at the group's volume.
- **Harm of a wrong answer.** High: a summary that misstates a fact sits on the case record and
  can mislead a reviewer or a later contact with the taxpayer, and a language model can state
  things that are not in the file. Only the fields the summary needs are sent, and never to an
  outside service.
- **Who checks the output.** The examiner who worked the case reads, corrects and signs off every
  summary before it goes on the cover sheet; the model only drafts.

### Letters about paying over time, sent to one of three teams

**Choice: trained model.**

- **Labelled data.** 6,000 past letters, each marked with the team that answered it: enough to
  train a text classifier and to measure its accuracy for each team on letters held back from
  training, before it routes any real letter.
- **Cost.** To build: low, a simple classifier (for example TF-IDF with logistic regression)
  trained once. To run: close to nothing for about 40 letters a week, and the letters stay inside
  the group's systems.
- **Harm of a wrong answer.** Low and recoverable: a letter sent to the wrong team waits until
  that team sends it on, so the taxpayer's answer is delayed, not lost or decided wrongly.
- **Who checks the output.** The team that receives each letter checks it and sends on any that
  are not theirs; the mail room reviews the letters the model is least sure about and tracks how
  often letters are misrouted.

## Files and limits

**Files under `outputs/` that belong to this report** (no practice files are submitted):

- `outputs/runs.csv`: the two candidate runs, their parameters and metrics, written by the
  notebook's export helper (section 3).
- `outputs/holdout_predictions.csv`: for each run, every closed-result 2023 return with
  `run_id, return_id, change_score, selected, actual_change` (2 x 1,000 rows; section 4).
- `outputs/new_returns_list.csv`: all 500 new 2024 returns in score order with `change_score` and
  `selected`, the 20 selected at the top (section 4).

**Commit and run.**

- Notebook source commit SHA: `<FULL 40-CHARACTER SHA OF THE COMMIT YOU RAN>`
- Chosen MLflow run ID: `<logistic_regression run_id FROM THE EVIDENCE RUN's outputs/runs.csv>`
  (experiment `week-04-challenge`). Each run of the notebook creates new run IDs, so this and the
  IDs quoted above must be taken from the evidence run.

**Pinned inputs and environment.**

- Inputs, read with `versionAsOf`: `training.to6_challenge4_inputs.closed_returns` version 34;
  `training.to6_challenge4_inputs.new_returns` version 13.
- Effective versions on the assigned serverless environment: Python 3.12.3, scikit-learn 1.7.2,
  MLflow 3.12.0, SHAP 0.49.1 (pinned with `%pip install shap==0.49.1`), pandas 2.3.3,
  NumPy 2.3.4.
- Seed: `random_state = 42` for both candidates. Rows are sorted by `return_id` after reading.
- Tie rule: score descending, then `return_id` ascending; flags stop at capacity, 4 per 100
  returns scored (`n * 4 // 100`), so a list never exceeds capacity.
- Scores are written at full precision (`%.17g`); read them back with
  `float_precision="round_trip"` to compare them exactly.

**Regenerating the three CSVs from scratch.**

1. Open the fork's Git folder on branch `main` at the commit above, open `notebook.py` and attach
   the compute named in Classroom with the assigned serverless Python 3.12 environment.
2. Run the runtime check, then `%pip install shap==0.49.1`, then
   `dbutils.library.restartPython()`, then the setup cell (it names the input tables,
   `EXPERIMENT` and `OUTPUTS`).
3. Run every cell from top to bottom (Run all), without editing. Section 3 logs two new runs and
   writes `outputs/runs.csv`; section 4 writes `outputs/holdout_predictions.csv` and
   `outputs/new_returns_list.csv`.
4. Commit and push this report and the three CSVs to `main`.

**What could not be checked.**

- The 2024 list cannot be judged: those returns have no results yet, so its quality rests on the
  2023 holdout alone.
- The 2023 holdout contains only returns the group chose to examine in the past; how the model
  ranks returns that past selection would have skipped is unknown.
- Why group B's precision and recall are lower (section "Groups A and B"); 12 selections and 30
  changes are too few to say whether the gap is real or lasting.
- The six-hour cost of a no-change examination and the value of a found change are taken from
  the task as given; they were not measured.
- Whether the commit SHA, the run IDs and the files on GitHub match this report can only be
  confirmed after the evidence run is committed and pushed.
