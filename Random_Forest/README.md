# Fraud Detectives | Random Forest handoff

**Final Random Forest: 680 trees with earlier transaction history.** It scored **0.891106 private ROC-AUC** and **0.918181 public ROC-AUC** on Kaggle, submission **59126829**. The private score is the one to use for the final Kaggle comparison.

[Download the scored Kaggle CSV](submission_random_forest_history_680.csv). It contains 506,691 transaction IDs and their fraud probabilities.

## Slide and report outline

| Slide | Main point | Result or visual to use |
|---|---|---|
| 1. Problem and data | Rank fraud risk on IEEE-CIS transactions. Only 20,663 of 590,540 labeled transactions were fraud (3.50%). | Show why ROC-AUC and precision–recall metrics complement accuracy. |
| 2. Experimental setup | Split labeled data by time: 413,378 train, 88,581 validation, and 88,581 local test. Fit preprocessing on training data. Select settings on validation. | Show the three chronological windows and the separate Kaggle test. |
| 3. Baseline to stronger forest | Start with the Homework 6-style tree, then compare Random Forests and change one feature group or configuration at a time. | On 100,000 training rows, the core tree scored 0.6987 and the core forest scored 0.8528 on the same validation rows. |
| 4. Feature engineering | Keep amounts, counts, timing, and distances continuous. One-hot encode categorical fields and handle missing inputs. Add earlier activity for a card-and-address group. | History adds prior transaction count, seconds since the previous transaction, and current amount divided by the prior mean. Same-time transactions do not count toward each other's history. |
| 5. Results and tradeoff | Show the Kaggle progression below. Compare 340 and 680 trees on the same training setup. | The private gain was 0.001162, while full-data fit time went from 3:31 to 8:58. |
| 6. Team comparison | Compare the same model evaluation protocol across teammates. | Final private Kaggle ROC-AUC was 0.891106 for Random Forest and 0.877637 as reported for Logistic Regression. Add the Naive Bayes result when the team has it. |

The final forest uses Gini impurity, maximum depth 22, a minimum of four samples per leaf, square-root feature sampling at each split, and a bootstrap sample of 75% of the available training rows per tree. Seed 3 makes the experiment reproducible. Each tree learns threshold rules, and the forest averages the trees' fraud probabilities.

## Results to quote

| Kaggle configuration | Training rows | Public ROC-AUC | Private ROC-AUC |
|---|---:|---:|---:|
| 80 trees, original features | 590,540 | 0.914377 | 0.885129 |
| 80 trees, history features | 590,540 | 0.912841 | 0.887259 |
| 160 trees, history features | 590,540 | 0.915073 | 0.888815 |
| 340 trees, history features | 590,540 | 0.917166 | 0.889944 |
| **680 trees, history features** | **590,540** | **0.918181** | **0.891106** |

- **0.908372** is the 680-tree model's local validation ROC-AUC after training on the first 70%.
- **0.880422** is the earlier 80-tree forest's local held-out ROC-AUC. Attribute it explicitly if used in slides.
- **0.888593** is the 80%-trained forest's ROC-AUC on the same final 15% of rows in a separate retrospective split experiment. Keep it with the split experiment.
- The last-hour and last-day counts gained only 0.000434 validation ROC-AUC in the 340-tree experiment and lowered average precision. The 680-tree Kaggle submission uses the original history features.

Suggested report wording: “We selected settings using a chronological validation window. We then refit the 680-tree Random Forest on all 590,540 labeled transactions and scored the official Kaggle test. The resulting submission achieved 0.891106 private ROC-AUC.”

## Code and artifacts

| Files | Purpose |
|---|---|
| [baseline.py](baseline.py) | Baseline tree and forest, shared preprocessing, and evaluation. |
| [fraud_features.py](fraud_features.py) | Earlier activity and identity feature calculations. |
| [random_forest_final.py](random_forest_final.py), [kaggle_submission.py](kaggle_submission.py) | Display saved results, reproduce the refit, verify a CSV, and optionally submit it with approval. |
| [Random_Forest_Summary.md](Random_Forest_Summary.md) | Detailed experiment history, settings, and timings. Historical commands document the original development runs. |
| [history_680_validation.json](history_680_validation.json), [history_680_kaggle_refit.json](history_680_kaggle_refit.json), [final_kaggle_scores.json](final_kaggle_scores.json) | Final validation metrics, exact full-data configuration, and confirmed Kaggle scores. |

## Run from the repository root

Use an environment with NumPy, pandas, SciPy, scikit-learn, and Matplotlib. The verified course environment used Python 3.14.7 and scikit-learn 1.9.1. The saved score report reads local JSON and requires neither competition data nor a Kaggle login.

```powershell
& "..\.venv\Scripts\python.exe" -B ".\Random_Forest\random_forest_final.py" --report
```

If your interpreter is already selected or activated, replace the first part of the command with `python`. For reproduction, download the competition files through your own Kaggle account and pass your local `train_transaction.csv` path. Keep `test_transaction.csv` and `sample_submission.csv` alongside it.

```powershell
python -B Random_Forest/random_forest_final.py kaggle --data "PATH_TO/train_transaction.csv" --selection Random_Forest/history_680_validation.json --trees 680
```

This writes a fresh prediction CSV and model report locally. The Kaggle CLI is only required for upload and live score lookup.

## What to add to Git

The core handoff and the scored Kaggle CSV can be staged from the repository root in PowerShell:

```powershell
$rfFiles = @(
  'Random_Forest/README.md', 'Random_Forest/Random_Forest_Summary.md',
  'Random_Forest/baseline.py', 'Random_Forest/fraud_features.py', 'Random_Forest/kaggle_submission.py',
  'Random_Forest/random_forest_final.py',
  'Random_Forest/refinement_results.json', 'Random_Forest/feature_engineering_results.json',
  'Random_Forest/history_680_validation.json', 'Random_Forest/history_680_kaggle_refit.json',
  'Random_Forest/final_kaggle_scores.json'
)
git add -- $rfFiles
git add -- Random_Forest/.gitattributes
git add -f -- Random_Forest/submission_random_forest_history_680.csv
git diff --cached --stat
git diff --cached --name-only
```

Keep raw Kaggle data, other generated prediction CSVs, the personal `.code-workspace` file, timestamped duplicate outputs, the virtual environment, credentials, and personal Kaggle history out of the commit. After reviewing the staged files, commit on your project branch and share it through your team's GitHub workflow.
