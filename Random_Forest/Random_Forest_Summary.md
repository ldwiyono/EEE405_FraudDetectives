# Random Forest baseline

## Reproduce the experiments

Run these commands from the team repository using the course Python environment. Use fresh output filenames when rerunning an experiment.

```powershell
../.venv/Scripts/python.exe -B Random_Forest/baseline.py --output Random_Forest/baseline_core.json
../.venv/Scripts/python.exe -B Random_Forest/baseline.py --feature-set extended --train-sizes 100000 --output Random_Forest/baseline_extended.json
```

The first pass reads only `TransactionDT` to reproduce the team's 70th and 85th percentile cutoffs. Timestamp ties stay together. The resulting partitions have 413,378 training rows, 88,581 validation rows, and 88,581 held-out rows. The feature pass reads only selected columns up to the validation boundary in 25,000-row chunks. It retains the requested training sample and all validation rows. The seeded samples are nested and contain 688 and 3,548 fraud cases respectively. Validation contains 3,042 fraud cases. No model scored the held-out rows or used the official Kaggle test.

## Feature choices

- **Core** uses transaction amount, `C1–C14` counts, and 11 product, card, address and email categories shared with logistic regression.
- **Extended** adds `D1–D15`, both distance columns, and the first 12 V columns from the teammate's checked-in list. The V values are anonymized. This experiment measures the block jointly.
- Numeric values stay continuous. Training medians fill missing values, and numeric columns with missing values in the sampled training data get missingness indicators. Each categorical column gets up to 12 one-hot outputs. Missing values enter as a named level and can be grouped with infrequent levels. Unseen levels use the infrequent bucket where present and otherwise produce all zeros for that column.
- Trees learn split thresholds and combine branches, so the baseline skips the logistic regression scaling, quantile bins and explicit product interactions. Strictly earlier card activity is a candidate for a separate experiment. Raw transaction IDs, raw time offsets, identity data and history features are excluded from these fits.

## Models

The Homework 6 tree uses Gini impurity, maximum depth 3, a minimum of 15 samples per leaf, and seed 3. The forest uses 40 Gini trees for a quick first comparison. Each tree draws 75% of the training sample size with replacement and considers roughly the square root of the encoded features per split. This makes trees less alike and reduces the work for each split. Depth 12 allows additional interactions, and the 15-sample leaf minimum limits very small leaves. Both models start with uniform class weights and a minimum split size of 2. The forest uses two workers.

## Measured validation results

| Model | Features | Train rows | Train ROC-AUC | Val ROC-AUC | Accuracy | Precision | Recall | F1 | Errors | Fit (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tree | Core | 20,000 | 0.7178 | 0.6902 | 0.9694 | 0.6521 | 0.2347 | 0.3452 | 2,709 | 0.08 |
| Forest | Core | 20,000 | 0.9147 | 0.8366 | 0.9673 | 0.5397 | 0.3241 | 0.4050 | 2,897 | 0.25 |
| Tree | Core | 100,000 | 0.7055 | 0.6987 | 0.9678 | 0.5847 | 0.2110 | 0.3101 | 2,856 | 0.46 |
| Forest | Core | 100,000 | 0.8978 | 0.8528 | 0.9672 | 0.5339 | 0.3442 | 0.4185 | 2,909 | 1.60 |
| Tree | Extended | 100,000 | 0.6441 | 0.6297 | 0.9661 | 0.5120 | 0.2673 | 0.3512 | 3,004 | 0.72 |
| Forest | Extended | 100,000 | 0.9021 | 0.8671 | 0.9665 | 0.5175 | 0.3748 | 0.4347 | 2,965 | 2.22 |

Each model's cutoff maximizes F1 on the validation scores. Threshold-based validation metrics therefore describe the same window used to choose the cutoff. At its cutoff of 0.1549, the extended forest detected 1,140 of 3,042 fraud cases and flagged 1,063 legitimate transactions. Its average precision was 0.4296. An always-legitimate classifier would have 96.57% validation accuracy with zero fraud recall.

The extended block improved forest validation ROC-AUC by 0.0142 and reduced the shallow tree's ROC-AUC by 0.0690. The next feature experiment can isolate timing/distance from the V columns on the same rows. The current results measure whole configurations, including different depth settings for the tree and forest.

The training and validation feature matrices together used 51.8 MiB for the 20,000-row core experiment, 90.6 MiB for the 100,000-row core experiment, and 132.4 MiB for the extended experiment. These figures exclude the data frame, temporary copies, and models. Fit times exclude CSV reads, preprocessing, and scoring. The JSON records preserve parameters, encoded feature names, full train and validation metrics, confusion matrices, and timings.

## Model 1 library forest experiments

```powershell
../.venv/Scripts/python.exe -B Random_Forest/random_forest_model1.py --output Random_Forest/model1_results.json
```

The script reuses the baseline preprocessing and chronological split. At 100,000 training rows with the original forest settings, validation ROC-AUC was 0.8528 for core, 0.8699 for core plus timing and distance, 0.8495 for core plus the 12 V columns, and 0.8671 for the combined set. Timing and distance were selected for the parameter comparisons.

| Configuration | Validation ROC-AUC at 100,000 rows | Validation ROC-AUC at 200,000 rows |
|---|---:|---:|
| Original forest | 0.8699 | |
| 80 trees | 0.8721 | |
| Depth 18 and 8 samples per leaf | 0.8790 | 0.8884 |
| Bootstrap-balanced class weights | 0.8762 | 0.8793 |
| 20% of features considered per split | 0.8728 | |

The best measured run uses 40 trees, depth 18, 8 samples per leaf, square-root feature sampling, a 75% bootstrap sample, and uniform class weights. It fit in 6.70 seconds using two workers. Its train ROC-AUC was 0.9529 and average precision on validation was 0.4815. At the validation-selected cutoff, it detected 1,331 of 3,042 fraud cases, with 1,240 false positives and F1 of 0.4743. The two encoded matrices occupied 176.1 MiB. The held-out test was reserved. All configurations in this experiment use scikit-learn forests, pending confirmation of the course's custom implementation requirements.

## Full training partition

```powershell
../.venv/Scripts/python.exe -B Random_Forest/random_forest_model1.py --full-training --output Random_Forest/full_training_results.json
```

The team takes the earliest 70% of 590,540 labeled transactions for training, which gives 413,378 rows. The following 88,581 rows are used for validation. The last 88,581 rows are reserved for final testing. All three runs below used core plus timing and distance and a minimum of eight samples per leaf.

| Trees | Maximum depth | Validation ROC-AUC | Validation F1 | Fit (s) |
|---:|---:|---:|---:|---:|
| 40 | 18 | 0.8937 | 0.4923 | 16.31 |
| 80 | 18 | 0.8965 | 0.4965 | 37.14 |
| 40 | 22 | 0.8955 | 0.5065 | 23.67 |

At depth 18 with 40 trees, increasing training from 200,000 to 413,378 rows raised validation ROC-AUC from 0.8884 to 0.8937. The 80-tree model had the highest ROC-AUC and achieved 0.5055 average precision. At its validation-selected cutoff, it detected 1,418 fraud cases and flagged 1,252 legitimate transactions. The depth-22 configuration achieved the highest validation F1. The team's logistic regression summary reports 0.8931 validation ROC-AUC on the same partition sizes with different features. Final ranking remains open pending held-out evaluation.

## Depth and leaf-size refinement

```powershell
../.venv/Scripts/python.exe -B Random_Forest/random_forest_model1.py --refine --output Random_Forest/refinement_results.json
```

All three runs use the same 413,378 training rows, core plus timing and distance features, 80 trees, and maximum depth 22. The split and preprocessing are shared across the comparison.

| Minimum samples per leaf | Train ROC-AUC | Validation ROC-AUC | Validation F1 | Fit (s) |
|---:|---:|---:|---:|---:|
| 8 | 0.9647 | 0.9002 | 0.5054 | 34.92 |
| 4 | 0.9751 | 0.9029 | 0.5165 | 35.62 |
| 16 | 0.9533 | 0.8979 | 0.4847 | 34.20 |

The four-sample leaf model is the leading library candidate. Its validation average precision was 0.5275. At the F1-selected validation cutoff of 0.2160, it caught 1,318 fraud cases and flagged 744 legitimate transactions. The previous 0.8965 ROC-AUC candidate caught 1,418 fraud cases and flagged 1,252 legitimate transactions at its own cutoff. The gain in ranking quality came with a more selective F1 operating point. The encoded training and validation matrices occupied 306.4 MiB combined. These figures describe validation. The held-out test remains reserved.

## Final local evaluation

The forest configuration and cutoff (0.215981) were locked from `refinement_results.json` before evaluating the last 88,581 labeled transactions. Preprocessing and forest fitting used the first 413,378 transactions. The fit took 37.65 seconds and scoring the encoded held-out matrix took 0.60 seconds.

| Metric | Validation | Held-out test |
|---|---:|---:|
| ROC-AUC | 0.9029 | 0.8804 |
| Average precision | 0.5275 | 0.4808 |
| Accuracy | 97.21% | 96.90% |
| Precision | 63.92% | 57.19% |
| Recall | 43.33% | 43.20% |
| F1 | 0.5165 | 0.4922 |
| Misclassifications | 2,468 | 2,748 |

The forest detected 1,332 of 3,083 held-out fraud cases and flagged 997 legitimate transactions. Logistic regression reported 0.8710 held-out ROC-AUC on the same chronological split. The forest's margin was 0.0094 ROC-AUC with each model using its own features. A team-wide ranking also needs the Naive Bayes result on these rows.

```powershell
../.venv/Scripts/python.exe -B Random_Forest/random_forest_final.py local --output Random_Forest/final_local_results.json --artifact Random_Forest/final_test_curves.png
../.venv/Scripts/python.exe -B Random_Forest/random_forest_final.py kaggle --output Random_Forest/final_kaggle_refit.json --artifact Random_Forest/submission_random_forest.csv
```

Use new output paths to reproduce a saved run. The local score describes the 70%-trained scikit-learn forest. The Kaggle refit applies the same model settings and preprocessing recipe to all labeled data and predicts the official test in batches. The custom implementation scope still depends on the course rubric.

## Kaggle refit

The refit used all 590,540 labeled transactions. Forest fitting took 60.15 seconds. Reading and scoring the official test and aligning its predictions took 10.49 seconds. The generated CSV contains 506,691 probabilities in sample submission order. The file is ready for submission. A leaderboard ROC-AUC requires a scored Kaggle submission.

### Kaggle CLI workflow

From the repository root in the VS Code terminal, run the following with the course environment:

```powershell
../.venv/Scripts/python.exe -B Random_Forest/kaggle_submission.py verify
../.venv/Scripts/python.exe -B Random_Forest/kaggle_submission.py scores
```

When you approve uploading the verified file, run:

```powershell
../.venv/Scripts/python.exe -B Random_Forest/kaggle_submission.py submit --approve
```

Run `scores` again once Kaggle has processed the submission. It shows public and private ROC-AUC when Kaggle provides them. The script assigns each upload a unique Kaggle description and stores the CSV checksum, model report, submission reference, status, and scores in the Git-ignored `Random_Forest/.kaggle_history/` folder. Authentication stays with the official Kaggle CLI in the course environment.

To regenerate predictions, run the `kaggle` refit command above with new output paths. For a different generated CSV, pass its path to `verify --file` and pass both `--file` and the corresponding `--model-report` to `submit`. The report's checksum must match the CSV.

## Transaction history and device identity

These follow-up experiments used the existing 413,378 training rows, 88,581 validation rows, and the same 80-tree forest with depth 22 and a four-sample leaf minimum. The previously reported local test and Kaggle scores belong to the original forest.

History adds prior transaction count, seconds since the previous transaction, and amount divided by the earlier mean amount. The grouping key uses four card codes and an address code as a proxy for related transactions. Rows with missing primary card codes receive missing history features. Transactions at the same timestamp share the same prior history. Device identity adds four flags for a matched identity row, mobile, desktop, and the presence of device information.

| Features added | Validation ROC-AUC | Average precision | F1 | Recall |
|---|---:|---:|---:|---:|
| Original benchmark | 0.9029 | 0.5275 | 0.5165 | 43.33% |
| History | 0.9035 | 0.5257 | 0.5198 | 48.13% |
| Identity | 0.9032 | 0.5285 | 0.5219 | 46.09% |
| History and identity | 0.9015 | 0.5229 | 0.5124 | 47.70% |

History led on ROC-AUC by 0.00066 over the original, while identity alone led on F1 and average precision. Each F1 uses its own validation-selected cutoff. The history gain is small and comes from the same validation window used for earlier tuning.

```powershell
../.venv/Scripts/python.exe -B Random_Forest/random_forest_features.py --output Random_Forest/feature_engineering_results.json
../.venv/Scripts/python.exe -B Random_Forest/random_forest_final.py kaggle --selection Random_Forest/feature_engineering_results.json --output Random_Forest/history_kaggle_refit.json --artifact Random_Forest/submission_random_forest_history.csv
```

For a quick terminal run from the team repository, the final script also works without arguments:

```powershell
& "../.venv/Scripts/python.exe" -B "./Random_Forest/random_forest_final.py"
```

This refits the history candidate locally and prints the paths of a new timestamped CSV and model report. Use the explicit `kaggle` mode to reproduce the original feature set, or pass `--selection` to choose a saved configuration. Uploads remain a separate, explicitly approved step.

### Tree count with history

The 160-tree run kept depth 22, four samples per leaf, seed 3, and the same history features and chronological rows. Only the tree count changed. The 80-tree comparison is from the recorded feature experiment.

| Trees | Validation ROC-AUC | Average precision | F1 | Fit (s) |
|---:|---:|---:|---:|---:|
| 80 | 0.9035 | 0.5257 | 0.5198 | 56.04 |
| 160 | 0.9064 | 0.5294 | 0.5204 | 61.98 |

The 160-tree model leads by 0.00281 validation ROC-AUC. The fit times come from separate runs. This experiment uses the existing validation window, and the 160-tree model has no held-out or Kaggle score.

```powershell
../.venv/Scripts/python.exe -B Random_Forest/random_forest_features.py --history-trees 160 --output Random_Forest/history_tree_count_results.json
```

### Incremental tree sweep and scored 160-tree refit

The local sweep added 20 trees at a time to the same seeded history forest without rebuilding existing trees. It used 413,378 training rows and 88,581 validation rows. The first decline occurred at 200 trees.

| Trees | Validation ROC-AUC | Validation F1 | Cumulative forest fit (s) |
|---:|---:|---:|---:|
| 160 | 0.906356 | 0.5204 | 65.33 |
| 180 | 0.906519 | 0.5197 | 73.42 |
| 200 | 0.906385 | 0.5192 | 81.86 |

The 180-tree model gained about 0.000163 ROC-AUC over 160 on this validation window. Its Kaggle score is unknown. The 160-tree refit used all 590,540 labeled transactions and took 100.34 seconds to fit.

| History trees | Kaggle submission | Public ROC-AUC | Private ROC-AUC |
|---:|---:|---:|---:|
| 80 | 59123396 | 0.912841 | 0.887259 |
| 160 | 59124099 | 0.915073 | 0.888815 |

```powershell
../.venv/Scripts/python.exe -B Random_Forest/random_forest_features.py --history-trees 160 --sweep-max-trees 400 --output Random_Forest/history_tree_sweep_results.json
```

### 340-tree follow-up

The 340-tree history forest used the same seed, depth, leaf minimum, bootstrap fraction, features, and chronological validation rows as the 160-tree model. Validation ROC-AUC rose from 0.906356 to 0.907514 and average precision from 0.5294 to 0.5316. Validation F1 at each model's own cutoff fell from 0.5204 to 0.5164. Fit time rose from 61.98 to 138.74 seconds in the recorded runs. The earlier dip at 200 trees was a local dip in the tested sequence.

The 340-tree refit trained on all 590,540 labeled rows in 210.65 seconds. Kaggle submission 59125266 scored 0.917166 public ROC-AUC and 0.889944 private ROC-AUC, improvements of 0.002093 and 0.001129 over the 160-tree submission, respectively.

```powershell
../.venv/Scripts/python.exe -B Random_Forest/random_forest_features.py --history-trees 340 --output Random_Forest/history_340_validation.json
../.venv/Scripts/python.exe -B Random_Forest/random_forest_final.py kaggle --selection Random_Forest/history_340_validation.json --trees 340 --output Random_Forest/history_340_kaggle_refit.json --artifact Random_Forest/submission_random_forest_history_340.csv
```

### Recent transaction counts

Added counts for the previous hour and previous 24 hours for each card-and-address group, using transactions at strictly earlier timestamps. Both runs used 340 trees, depth 22, the same seed, and the same chronological training and validation rows.

| Feature set | Validation ROC-AUC | Average precision | F1 | Fit (s) |
|---|---:|---:|---:|---:|
| History benchmark | 0.907514 | 0.5316 | 0.5164 | 138.74 |
| History plus recent counts | 0.907947 | 0.5292 | 0.5164 | 165.73 |

The recent counts gained 0.000434 ROC-AUC, with lower average precision and nearly identical F1. This is a validation experiment. The history benchmark still holds the best confirmed Kaggle score.

```powershell
../.venv/Scripts/python.exe -B Random_Forest/random_forest_features.py --recent-counts --output Random_Forest/recent_counts_validation.json
```

### 680-tree validation follow-up

The 680-tree run used the original history feature set, depth 22, four samples per leaf, and the same chronological training and validation rows as the 340-tree benchmark.

| Trees | Validation ROC-AUC | Average precision | F1 | Fit (s) | Validation prediction (s) |
|---:|---:|---:|---:|---:|---:|
| 340 | 0.907514 | 0.5316 | 0.5164 | 138.74 | 1.89 |
| 680 | 0.908372 | 0.5326 | 0.5162 | 439.44 | 4.49 |

The larger forest gained 0.000859 validation ROC-AUC. Timings were measured in separate runs. Prediction time measures scoring the encoded validation matrix.

The separate 680-tree refit trained on all 590,540 labeled transactions in 538.44 seconds. Kaggle submission 59126829 scored 0.918181 public ROC-AUC and 0.891106 private ROC-AUC. The private score improved by 0.001162 over the 340-tree refit.

## Follow-up method comparison

```powershell
../.venv/Scripts/python.exe -B Random_Forest/random_forest_model1.py --compare-methods --output Random_Forest/method_comparison_results.json
```

Each model trained on the same 413,378 rows and used the same 160 encoded features, 80 trees, and four samples per leaf. Extra Trees randomizes candidate split thresholds in addition to sampling features.

| Method | Train ROC-AUC | Validation ROC-AUC | Validation F1 | Fit (s) |
|---|---:|---:|---:|---:|
| Random Forest, depth 22 | 0.9751 | 0.9029 | 0.5165 | 34.23 |
| Random Forest, depth 28 | 0.9846 | 0.9016 | 0.5268 | 35.97 |
| Extra Trees, depth 22 | 0.9387 | 0.8772 | 0.4551 | 37.24 |

The depth-22 Random Forest remains the ROC-AUC leader. Depth 28 improved F1 at its own validation-selected cutoff while widening the train-to-validation ROC-AUC gap. This follow-up used the previously reused validation window. The published held-out result and Kaggle refit remain tied to the original depth-22 selection.
