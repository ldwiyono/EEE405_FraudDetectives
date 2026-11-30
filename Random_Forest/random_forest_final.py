"""Evaluate the locked validation winner, then refit it for Kaggle."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

from baseline import (
    CORE_CATEGORICAL, DEFAULT_DATA, chronological_split, evaluate,
    fit_preprocessing, transform_features,
)
from kaggle_submission import HISTORY, file_sha256
from fraud_features import FEATURE_COLUMNS, kaggle_feature_blocks


def read_rows(path, dtypes, **options):
    return pd.read_csv(path, usecols=list(dtypes), dtype=dtypes, **options)


def fit_forest(path, rows, dtypes, numeric, estimator, parameters, extra_features=None):
    training = read_rows(path, dtypes, nrows=rows)
    if len(training) != rows:
        raise ValueError("Training row count does not match the locked split.")
    if extra_features is not None:
        if not extra_features.index.equals(training.index):
            raise ValueError("Engineered training features must align with transaction rows.")
        training[extra_features.columns] = extra_features
    start = perf_counter()
    X, imputer, encoder = fit_preprocessing(training, numeric)
    labels = training.pop("isFraud").to_numpy()
    del training
    preprocessing_seconds = perf_counter() - start
    model = estimator(**parameters)
    start = perf_counter()
    model.fit(X, labels)
    timings = {
        "preprocessing_seconds": preprocessing_seconds,
        "fit_seconds": perf_counter() - start,
        "training_matrix_mib": X.nbytes / 2**20,
    }
    print(f"Fit on {rows:,} transactions in {timings['fit_seconds']:.2f} s", flush=True)
    return model, imputer, encoder, timings


def plot_curves(labels, scores, path, name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    RocCurveDisplay.from_predictions(labels, scores, ax=axes[0], name=name)
    PrecisionRecallDisplay.from_predictions(labels, scores, ax=axes[1], name=name)
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray")
    axes[1].axhline(labels.mean(), linestyle="--", color="gray", label="Fraud prevalence")
    axes[1].legend()
    fig.suptitle(f"{name} on the chronological held-out test")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def kaggle_predictions(data, model, numeric, imputer, encoder, dtypes, extra_features=None):
    test_dtypes = {name: dtype for name, dtype in dtypes.items() if name != "isFraud"}
    test_dtypes["TransactionID"] = np.int64
    parts = []
    with read_rows(data.with_name("test_transaction.csv"), test_dtypes, chunksize=25_000) as reader:
        for batch in reader:
            if extra_features is not None:
                features = extra_features.iloc[batch.index[0]:batch.index[-1] + 1]
                if not features.index.equals(batch.index):
                    raise ValueError("Engineered test features must align with transaction rows.")
                batch[features.columns] = features
            X = transform_features(batch, numeric, imputer, encoder)
            parts.append(pd.Series(model.predict_proba(X)[:, 1], index=batch["TransactionID"]))
    scores = pd.concat(parts)
    sample = pd.read_csv(data.with_name("sample_submission.csv"), usecols=["TransactionID"])
    sample_ids = sample["TransactionID"]
    if not scores.index.is_unique or not sample_ids.is_unique or len(scores) != len(sample):
        raise ValueError("Expected exactly one score per sample submission ID.")
    sample["isFraud"] = scores.reindex(sample_ids).to_numpy()
    if not sample["isFraud"].between(0, 1).all():
        raise ValueError("Submission IDs or probabilities are invalid.")
    return sample


def show_final_results(project):
    selection = json.loads((project / "history_680_validation.json").read_text(encoding="utf-8"))
    validation = selection["selected"]
    refit = json.loads((project / "history_680_kaggle_refit.json").read_text(encoding="utf-8"))
    parameters = validation["parameters"]
    if parameters != refit["parameters"] or validation["feature_set"] != refit["feature_set"]:
        raise ValueError("The saved validation and Kaggle refit configurations differ.")

    print(f"Final Random Forest | {parameters['n_estimators']} trees | history features")
    print(f"Maximum depth {parameters['max_depth']} | minimum leaf size {parameters['min_samples_leaf']}")
    print(f"\nLocal validation: {validation['training_rows']:,} training rows")
    for label, key in [
        ("ROC-AUC", "roc_auc"), ("Average precision", "average_precision"),
        ("Accuracy", "accuracy"), ("Precision", "precision"), ("Recall", "recall"), ("F1", "f1"),
    ]:
        print(f"  {label:<18} {validation['validation'][key]:.6f}")
    print(f"  {'Fit time':<18} {validation['fit_seconds']:.2f} s")
    print(f"\nKaggle refit: {refit['training_rows']:,} training rows")
    print(f"  {'Fit time':<18} {refit['fit_seconds']:.2f} s")
    print(f"  {'Predictions':<18} {refit['submission_rows']:,}")
    records = [
        json.loads(path.read_text(encoding="utf-8")) for path in sorted(HISTORY.glob("*.json"))
    ]
    matches = [record for record in records if record["sha256"] == refit["submission_sha256"]]
    shared_scores = project / "final_kaggle_scores.json"
    if not matches and shared_scores.is_file():
        shared = json.loads(shared_scores.read_text(encoding="utf-8"))
        if shared["submission_sha256"] == refit["submission_sha256"]:
            matches = [shared]
    for record in matches:
        print(f"  Submission {record.get('kaggle_ref') or 'pending'}")
        print(f"  {'Public ROC-AUC':<18} {record.get('public_roc_auc') or 'Unavailable'}")
        print(f"  {'Private ROC-AUC':<18} {record.get('private_roc_auc') or 'Unavailable'}")
    if not matches:
        print("  No local Kaggle scoring record for this CSV.")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", nargs="?", choices=["local", "kaggle"],
        help="Omit to generate a Kaggle CSV for the history candidate.",
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--selection", type=Path, help="Saved validation selection JSON.")
    parser.add_argument("--trees", type=int, help="Refit this exact tree count from the saved feature experiments.")
    parser.add_argument("--output", type=Path, help="New JSON report file. Defaults to a timestamped file.")
    parser.add_argument("--artifact", type=Path, help="New plot PNG or submission CSV. Defaults to a timestamped file.")
    parser.add_argument("--report", action="store_true", help="Print the saved final 680-tree results without training.")
    args = parser.parse_args()
    project = Path(__file__).resolve().parent
    if args.report:
        show_final_results(project)
        return
    if args.selection is None:
        selection_name = "feature_engineering_results.json" if args.mode is None else "refinement_results.json"
        args.selection = project / selection_name
    args.mode = args.mode or "kaggle"
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    if args.output is None:
        args.output = project / f"{args.mode}_results_{run_id}.json"
    if args.artifact is None:
        artifact = "submission_random_forest" if args.mode == "kaggle" else "final_test_curves"
        suffix = ".csv" if args.mode == "kaggle" else ".png"
        args.artifact = project / f"{artifact}_{run_id}{suffix}"
    if args.output.exists() or args.artifact.exists() or args.output.resolve() == args.artifact.resolve():
        parser.error("Choose two distinct, new output files.")

    required_data = [args.data]
    if args.mode == "kaggle":
        required_data.extend(args.data.with_name(name) for name in ("test_transaction.csv", "sample_submission.csv"))
    missing = [path.name for path in required_data if not path.is_file()]
    if missing:
        parser.error(
            f"Missing Kaggle files in {args.data.parent}: {', '.join(missing)}. "
            "Extract the CSVs into data/ at the repository root, or pass --data with the path to train_transaction.csv."
        )

    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    selected = selection["selected"]
    if args.trees is not None:
        matches = [
            result for result in selection.get("experiments", [])
            if result["parameters"]["n_estimators"] == args.trees
        ]
        if len(matches) != 1:
            parser.error("--trees must match exactly one experiment in --selection.")
        selected, = matches
    train_end, val_end, total, _ = chronological_split(args.data)
    split = {"train": train_end, "validation": val_end - train_end, "held_out": total - val_end}
    if any(selection["split"][key] != count for key, count in split.items()) or selected["training_rows"] != train_end:
        raise ValueError("The data split does not match the saved validation experiment.")

    numeric = selection["numeric_feature_sets"][selected["feature_set"]]
    groups = selected.get("engineered_groups", [])
    engineered = {column for group in groups for column in FEATURE_COLUMNS[group]}
    dtypes = dict.fromkeys((column for column in numeric if column not in engineered), np.float32)
    dtypes.update(dict.fromkeys(CORE_CATEGORICAL, "string"))
    dtypes["isFraud"] = np.uint8
    rows = train_end if args.mode == "local" else total
    parameters = selected["parameters"]
    estimators = {"RandomForestClassifier": RandomForestClassifier, "ExtraTreesClassifier": ExtraTreesClassifier}
    estimator = estimators[selected.get("estimator", "RandomForestClassifier")]
    train_extra = test_extra = None
    if groups:
        if args.mode == "local":
            parser.error("Feature follow-ups use the existing validation window; use kaggle for a refit.")
        train_extra, test_extra = kaggle_feature_blocks(args.data, groups)
    model, imputer, encoder, timings = fit_forest(
        args.data, rows, dtypes, numeric, estimator, parameters, train_extra,
    )
    del train_extra
    report = {"mode": args.mode, "selection": args.selection.name, "split": split,
              "training_rows": rows, "estimator": estimator.__name__, "parameters": parameters,
              "feature_set": selected["feature_set"], "numeric_features": numeric,
              "categorical_features": CORE_CATEGORICAL, "engineered_groups": groups, **timings}

    if args.mode == "local":
        held_out = read_rows(args.data, dtypes, skiprows=range(1, val_end + 1))
        if len(held_out) != split["held_out"]:
            raise ValueError("Unexpected held-out row count.")
        labels = held_out["isFraud"].to_numpy()
        X = transform_features(held_out, numeric, imputer, encoder)
        start = perf_counter()
        scores = model.predict_proba(X)[:, 1]
        report["inference_seconds"] = perf_counter() - start
        report["threshold"] = selected["threshold"]
        report["validation"] = selected["validation"]
        report["held_out"] = evaluate(labels, scores, selected["threshold"])
        name = "Extra Trees" if estimator is ExtraTreesClassifier else "Random Forest"
        plot_curves(labels, scores, args.artifact, name)
        print(f"Held-out ROC-AUC: {report['held_out']['roc_auc']:.4f}", flush=True)
    else:
        start = perf_counter()
        submission = kaggle_predictions(args.data, model, numeric, imputer, encoder, dtypes, test_extra)
        report["prediction_seconds"] = perf_counter() - start
        report["submission_rows"] = len(submission)
        submission.to_csv(args.artifact, index=False, mode="x")
        report["submission_sha256"] = file_sha256(args.artifact)
        print(f"Saved {len(submission):,} probabilities", flush=True)

    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    print(f"Model report: {args.output}\nArtifact: {args.artifact}", flush=True)


if __name__ == "__main__":
    main()
