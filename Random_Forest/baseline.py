"""Train the Homework 6 decision tree and a Random Forest on IEEE-CIS data."""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier


SEED = 3  # The decision-tree seed from Homework 6, Problem 3.
DEFAULT_DATA = (
    Path(__file__).resolve().parents[2]
    / "Kaggle_Data" / "ieee-fraud-detection" / "train_transaction.csv"
)
CORE_NUMERIC = ["TransactionAmt", *[f"C{i}" for i in range(1, 15)]]
CORE_CATEGORICAL = [
    "ProductCD", "card1", "card2", "card3", "card4", "card5", "card6",
    "addr1", "addr2", "P_emaildomain", "R_emaildomain",
]
EXTRA_NUMERIC = [
    *[f"D{i}" for i in range(1, 16)], "dist1", "dist2",
    "V258", "V257", "V201", "V246", "V200", "V244",
    "V187", "V243", "V242", "V189", "V199", "V259",
]


def chronological_split(path):
    """Reproduce the team's cutoffs using only the transaction time column."""
    times = pd.read_csv(path, usecols=["TransactionDT"])["TransactionDT"]
    if times.isna().any() or not times.is_monotonic_increasing:
        raise ValueError("TransactionDT must be complete and sorted in CSV order.")
    cutoffs = times.quantile([0.70, 0.85])
    train_end, validation_end = times.searchsorted(cutoffs, side="right")
    return int(train_end), int(validation_end), len(times), cutoffs.tolist()


def load_experiment_rows(path, dtypes, train_sample, train_end, validation_end):
    """Keep only the largest training sample and the full validation window."""
    keep = np.zeros(validation_end, dtype=bool)
    keep[train_sample] = True
    keep[train_end:] = True
    selected = []
    start = 0
    with pd.read_csv(
        path, usecols=list(dtypes), dtype=dtypes, nrows=validation_end, chunksize=25_000,
    ) as reader:
        for chunk in reader:
            stop = start + len(chunk)
            selected.append(chunk.loc[keep[start:stop]])
            start = stop
    if start != validation_end:
        raise ValueError("CSV row count changed during loading.")
    return pd.concat(selected)


def fit_preprocessing(training, numeric_columns):
    """Fit numeric and categorical transformations on sampled training rows."""
    imputer = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
    train_numeric = imputer.fit_transform(training[numeric_columns])

    encoder = OneHotEncoder(
        max_categories=12, handle_unknown="infrequent_if_exist",
        sparse_output=False, dtype=np.float32,
    )
    train_categories = training[CORE_CATEGORICAL].fillna("__missing__")
    train_encoded = encoder.fit_transform(train_categories)
    return np.hstack((train_numeric, train_encoded)), imputer, encoder


def transform_features(frame, numeric_columns, imputer, encoder):
    numeric = imputer.transform(frame[numeric_columns])
    categories = encoder.transform(frame[CORE_CATEGORICAL].fillna("__missing__"))
    return np.hstack((numeric, categories))


def preprocess(training, validation, numeric_columns):
    X_train, imputer, encoder = fit_preprocessing(training, numeric_columns)
    features = [
        *imputer.get_feature_names_out().tolist(),
        *encoder.get_feature_names_out().tolist(),
    ]
    return (
        X_train,
        transform_features(validation, numeric_columns, imputer, encoder),
        features,
    )


def select_threshold(labels, scores):
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    denominator = precision[:-1] + recall[:-1]
    f1 = np.divide(
        2 * precision[:-1] * recall[:-1], denominator,
        out=np.zeros_like(denominator), where=denominator > 0,
    )
    return float(thresholds[f1.argmax()])


def evaluate(labels, scores, threshold):
    predicted = scores >= threshold
    return {
        "roc_auc": roc_auc_score(labels, scores),
        "average_precision": average_precision_score(labels, scores),
        "accuracy": accuracy_score(labels, predicted),
        "precision": precision_score(labels, predicted, zero_division=0),
        "recall": recall_score(labels, predicted, zero_division=0),
        "f1": f1_score(labels, predicted, zero_division=0),
        "misclassifications": int(np.count_nonzero(labels != predicted)),
        "confusion_matrix": confusion_matrix(labels, predicted, labels=[0, 1]).tolist(),
    }


def run_model(name, model, X_train, y_train, X_val, y_val):
    start = perf_counter()
    model.fit(X_train, y_train)
    fit_seconds = perf_counter() - start

    start = perf_counter()
    val_scores = model.predict_proba(X_val)[:, 1]
    validation_inference_seconds = perf_counter() - start
    threshold = select_threshold(y_val, val_scores)
    train_scores = model.predict_proba(X_train)[:, 1]
    train_result = evaluate(y_train, train_scores, threshold)
    val_result = evaluate(y_val, val_scores, threshold)
    print(
        f"{name}: train ROC-AUC {train_result['roc_auc']:.4f}, "
        f"validation ROC-AUC {val_result['roc_auc']:.4f}, "
        f"validation F1 {val_result['f1']:.4f}, fit {fit_seconds:.2f} s",
        flush=True,
    )
    return {
        "model": name,
        "parameters": model.get_params(),
        "threshold": threshold,
        "fit_seconds": fit_seconds,
        "validation_inference_seconds": validation_inference_seconds,
        "train": train_result,
        "validation": val_result,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--train-sizes", type=int, nargs="+", default=[20_000, 100_000])
    parser.add_argument("--feature-set", choices=["core", "extended"], default="core")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    train_end, validation_end, total, cutoffs = chronological_split(args.data)
    sizes = sorted(set(args.train_sizes))
    if sizes[0] < 2 or sizes[-1] > train_end:
        parser.error(f"Training sizes must be between 2 and {train_end:,}.")

    numeric = CORE_NUMERIC + (EXTRA_NUMERIC if args.feature_set == "extended" else [])
    dtypes = dict.fromkeys(numeric, np.float32)
    dtypes.update(dict.fromkeys(CORE_CATEGORICAL, "string"))
    dtypes["isFraud"] = np.uint8
    permutation = np.random.default_rng(SEED).permutation(train_end)
    frame = load_experiment_rows(args.data, dtypes, permutation[:sizes[-1]], train_end, validation_end)
    validation = frame.iloc[sizes[-1]:]
    y_val = validation["isFraud"].to_numpy()

    results = {
        "seed": SEED,
        "versions": {"numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__},
        "split": {
            "train_rows": train_end, "validation_rows": validation_end - train_end,
            "held_out_rows": total - validation_end, "time_cutoffs": cutoffs,
        },
        "feature_set": args.feature_set,
        "numeric_columns": numeric,
        "categorical_columns": CORE_CATEGORICAL,
        "categorical_max_categories": 12,
        "validation_fraud": int(y_val.sum()),
        "runs": [],
    }
    for size in sizes:
        # Prefixes of the seeded permutation give nested training samples.
        training = frame.loc[np.sort(permutation[:size])]
        y_train = training["isFraud"].to_numpy()
        if np.unique(y_train).size != 2:
            parser.error(f"The {size:,}-row training sample must contain both classes.")
        start = perf_counter()
        X_train, X_val, features = preprocess(training, validation, numeric)
        print(f"{size:,} training rows, {len(y_val):,} validation rows, {len(features)} features", flush=True)
        run = {
            "training_rows": size,
            "training_fraud": int(y_train.sum()),
            "preprocessing_seconds": perf_counter() - start,
            "matrix_mib": (X_train.nbytes + X_val.nbytes) / 2**20,
            "encoded_features": features,
            "models": [],
        }
        models = {
            "decision_tree": DecisionTreeClassifier(max_depth=3, min_samples_leaf=15, random_state=SEED),
            "random_forest": RandomForestClassifier(
                n_estimators=40, max_depth=12, min_samples_leaf=15,
                max_features="sqrt", max_samples=0.75, n_jobs=2, random_state=SEED,
            ),
        }
        for name, model in models.items():
            run["models"].append(run_model(name, model, X_train, y_train, X_val, y_val))
        results["runs"].append(run)
        del X_train, X_val

    with args.output.open("x", encoding="utf-8") as output:
        json.dump(results, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
