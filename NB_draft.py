# EEE 591 project

# import block
from argparse import ArgumentParser
from pathlib import Path
from tempfile import NamedTemporaryFile
from sklearn import datasets

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from scipy.special import logsumexp
from sklearn.naive_bayes import GaussianNB, BernoulliNB
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits
import random as rand


# goals: implement Naive Bayes algorithm for IEEE-CIS fraud dataset
# be done by Thursday, Nov 17 hopefully
# lofty goals but I can do it through Christ who strengthens me


DATA_FILE = Path(__file__).resolve().with_name("train_transaction.csv")
SPLIT_SUBMISSION_FILENAME = "submission_naive_bayes_70pct_train.csv"
REFIT_SUBMISSION_FILENAME = "submission_naive_bayes_equal_weighting.csv"
AMOUNT_AND_COUNTS = ["TransactionAmt"] + [f"C{i}" for i in range(1, 15)]
CATEGORIES = [
    "ProductCD", "card4", "card6", "card1", "card2", "card3", "card5",
    "addr1", "addr2", "P_emaildomain", "R_emaildomain",
]
IDENTITY_CATEGORIES = [
    "DeviceType", "DeviceInfo", "id_12", "id_15", "id_16", "id_23", "id_27",
    "id_28", "id_29", "id_30", "id_31", "id_33", "id_34", "id_35", "id_36",
    "id_37","id_38",
]
TIME_AND_DISTANCE = [f"D{i}" for i in range(1, 16)] + ["dist1", "dist2"]
# 60 V features used for development.
V_COLUMNS = [
    "V258", "V257", "V201", "V246", "V200", "V244", "V187", "V243", "V242", "V189",
    "V199", "V259", "V188", "V190", "V45", "V186", "V245", "V44", "V232", "V233",
    "V87", "V274", "V219", "V229", "V231", "V218", "V230", "V275", "V86", "V212",
    "V178", "V213", "V217", "V273", "V222", "V179", "V265", "V228", "V171", "V264",
    "V211", "V177", "V168", "V198", "V263", "V52", "V170", "V204", "V197", "V195",
    "V203", "V192", "V176", "V221", "V247", "V194", "V167", "V249", "V193", "V256",
]
QUANTILES = [0, .01, .05, .10, .20, .30, .40, .50, .60, .70, .80, .90, .95, .99, .995]


def bin_values(values, train_size):
    #Learn bin boundaries from training values; assign missing values to bin zero
    training = values[:train_size]
    training = training[np.isfinite(training)]
    bins = np.zeros(len(values), dtype=np.uint8)
    if training.size:
        edges = np.unique(np.quantile(training, QUANTILES))
        observed = np.isfinite(values)
        bins[observed] = np.searchsorted(edges, values[observed], side="left") + 1
    return bins


def one_hot_bins(bin_columns, partitions, group_codes=None, group_count=1):
    #Create one sparse indicator per row per binned column
    output = []
    bins_per_feature = len(QUANTILES) + 2
    for part in partitions:
        codes = np.empty((len(bin_columns[0][part]), len(bin_columns)), dtype=np.int32)
        for index, column in enumerate(bin_columns):
            codes[:, index] = column[part]
            codes[:, index] += index * bins_per_feature
        width = len(bin_columns) * bins_per_feature
        if group_codes is not None:
            codes += group_codes[part, None].astype(np.int32) * width
        indices = codes.ravel()
        indptr = np.arange(0, indices.size + 1, len(bin_columns), dtype=np.int32)
        output.append(csr_matrix(
            (np.ones(indices.size, dtype=np.float32), indices, indptr),
            shape=(len(codes), group_count * width),
        ))
    return output


def encode_categories(frame, partitions, min_frequency=50):
    #Learn categories from training rows and apply them to the later rows
    encoder = OneHotEncoder(
        min_frequency=min_frequency, handle_unknown="infrequent_if_exist"
    )
    training = encoder.fit_transform(frame.iloc[partitions[0]])
    return [training, *(encoder.transform(frame.iloc[part]) for part in partitions[1:])]


def history_features(frame, category_labels, partitions):
    #Describe strictly earlier activity for two groups of related transactions
    date = frame["TransactionDT"]
    amount = frame["TransactionAmt"]
    train_size = partitions[0].stop
    card = category_labels[["card1", "card2", "card3", "card5"]].agg("|".join, axis=1)
    card_address = card + "|" + category_labels["addr1"]
    first_seen_key = (
        (date // 86400 - frame["D1"].round()).astype("Int64")
        .astype("string").fillna("Missing")
    )
    categories = pd.DataFrame({
        "card": card,
        "card_address": card_address,
        "card_address_date": card_address + "|" + first_seen_key,
        "hour": (date // 3600 % 24).astype("string"),
        "day_of_week": (date // 86400 % 7).astype("string"),
        "amount_cents": (amount.mul(100).round().astype("int64") % 100).astype("string"),
    })
    binned_history = []
    for entity in ("card_address", "card_address_date"):
        events = pd.DataFrame({
            "entity": categories[entity],
            "time": date,
            "amount": amount,
        })
        # Combine equal timestamps to keep transactions together
        by_time = events.groupby(
            ["entity", "time"], sort=False, as_index=False
        ).agg(count=("amount", "size"), amount=("amount", "sum"))
        grouped = by_time.groupby("entity", sort=False)
        by_time["prior_count"] = grouped["count"].cumsum() - by_time["count"]
        prior_sum = grouped["amount"].cumsum() - by_time["amount"]
        by_time["prior_mean"] = prior_sum / by_time["prior_count"].where(
            by_time["prior_count"] > 0
        )
        by_time["seconds_since_prior"] = grouped["time"].diff()
        earlier_activity = events[["entity", "time"]].merge(
            by_time[["entity", "time", "prior_count", "prior_mean", "seconds_since_prior"]],
            on=["entity", "time"], validate="many_to_one", sort=False,
        )
        earlier_activity["amount_vs_prior"] = (
            amount.to_numpy() / earlier_activity["prior_mean"]
        )
        binned_history.extend(
            bin_values(earlier_activity[column].to_numpy(), train_size)
            for column in ("prior_count", "amount_vs_prior", "seconds_since_prior")
        )
    categorical = encode_categories(categories, partitions, min_frequency=25)
    history = one_hot_bins(binned_history, partitions)
    return [hstack([cat, numeric], format="csr") for cat, numeric in zip(categorical, history)]


def product_count_features(frame, partitions):
    # Let amount and count ranges have different effects in each product category
    product = frame["ProductCD"].astype("string").fillna("Missing")
    train_size = partitions[0].stop
    levels = product.iloc[partitions[0]].unique()
    product_codes = pd.Categorical(product, categories=levels).codes + 1
    bin_columns = [bin_values(frame[name].to_numpy(), train_size) for name in AMOUNT_AND_COUNTS]
    # Allow a distinct column for each product and bin combination.
    return one_hot_bins(
        bin_columns, partitions, group_codes=product_codes, group_count=len(levels) + 1
    )

def build_numeric_features(frame, partitions, transaction_files):
    # Yield aligned sparse input matrices in chronological partition order.
    # This constructs the feature matrix 

    # Standardize amounts and counts using training statistics
    scaler = StandardScaler()
    log_numeric = np.log1p(frame[AMOUNT_AND_COUNTS]) # logarithmic transformation
    training_medians = log_numeric.iloc[partitions[0]].median()
    log_numeric = log_numeric.fillna(training_medians) 
    training_numeric = scaler.fit_transform(log_numeric.iloc[partitions[0]]) # necessary given standardization of features
    numeric = [
        training_numeric,
        *(scaler.transform(log_numeric.iloc[part]) for part in partitions[1:]),
    ]

    for index in range(len(partitions)):
        matrix = numeric[index]
        numeric[index] = None
        yield matrix

def build_categorical_features(frame, partitions, transaction_files):
    # Yield aligned sparse input matrices in chronological partition order.
    train_size = partitions[0].stop
    categories = frame[CATEGORIES].astype("string").fillna("Missing")
    identity_categories = frame[IDENTITY_CATEGORIES].astype("string").fillna("Missing")
    original_categories = encode_categories(
        categories[CATEGORIES[:3]], partitions, min_frequency=None
    )
    added_categories = encode_categories(categories[CATEGORIES[3:]], partitions)
    identity_features = encode_categories(identity_categories,partitions,min_frequency=50)
    time_bins = [bin_values(frame[name].to_numpy(), train_size) for name in TIME_AND_DISTANCE]
    time_features = one_hot_bins(time_bins, partitions)
    history = history_features(frame, categories, partitions)

    # Read only the selected V columns and bin them separately
    v_frame = pd.concat(
        (pd.read_csv(path, usecols=V_COLUMNS, dtype=np.float32) for path in transaction_files),
        ignore_index=True,
    )
    v_bins = [bin_values(v_frame[name].to_numpy(), train_size) for name in V_COLUMNS]
    del v_frame
    engineered_features = one_hot_bins(v_bins, partitions)
    product_features = product_count_features(frame, partitions)

    feature_blocks = (
        original_categories, identity_features, added_categories, time_features,
        history, engineered_features, product_features,
    )
    for index in range(len(partitions)):
        matrix = hstack([blocks[index] for blocks in feature_blocks], format="csr")
        for blocks in feature_blocks:
            blocks[index] = None
        yield matrix

def select_threshold(labels, fraud_scores):
    # Choose the threshold that maximizes F1 on the validation split
    precision, recall, thresholds = precision_recall_curve(labels, fraud_scores)
    # The curve has one extra precision and recall point with no threshold.
    denominator = precision[:-1] + recall[:-1]
    f1 = np.divide(
        2 * precision[:-1] * recall[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    return thresholds[f1.argmax()]

def evaluate(labels, fraud_scores, threshold):
    # Evaluate ranking and fraud decisions at the chosen threshold
    predicted_fraud = fraud_scores >= threshold
    matrix = confusion_matrix(labels, predicted_fraud, labels=[0, 1])
    metrics = {
        "ROC-AUC": roc_auc_score(labels, fraud_scores),
        "Average precision": average_precision_score(labels, fraud_scores),
        "Precision": precision_score(labels, predicted_fraud, zero_division=0),
        "Recall": recall_score(labels, predicted_fraud, zero_division=0),
        "F1": f1_score(labels, predicted_fraud, zero_division=0),
    }
    return metrics, matrix

def combine_nb_predictions(binary_log, cont_log, binary_model,
                            binary_weight=1.0,
                            continuous_weight=0.25):

    prior = binary_model.class_log_prior_

    combined_log = (
        prior
        + binary_weight * (binary_log - prior)
        + continuous_weight * (cont_log - prior)
    )

    combined_log -= logsumexp(
        combined_log, axis=1, keepdims=True
    )

    return np.exp(combined_log[:, 1])


def write_submission(transaction_ids, scores, filename):
    project_folder = DATA_FILE.parent
    sample_ids = pd.read_csv(project_folder / "sample_submission.csv")["TransactionID"]
    if not transaction_ids.is_unique or not sample_ids.is_unique or len(sample_ids) != len(scores):
        raise ValueError("Expected exactly one prediction per Kaggle sample ID.")
    aligned_scores = pd.Series(scores, index=transaction_ids).reindex(sample_ids)
    if not aligned_scores.between(0, 1).all():
        raise ValueError("Kaggle predictions must match the sample IDs and be between zero and one.")
    submission = pd.DataFrame({"TransactionID": sample_ids, "isFraud": aligned_scores.to_numpy()})
    output_path = project_folder / filename
    with NamedTemporaryFile(mode="w", dir=project_folder, encoding="utf-8",
                            newline="", suffix=".csv", delete_on_close=False) as temporary:
        submission.to_csv(temporary, index=False)
        temporary.close()
        Path(temporary.name).replace(output_path)
    print(f"Saved {len(submission):,} Kaggle probabilities to {output_path}")

def main():
    parser = ArgumentParser(description=__doc__)
    submission_options = parser.add_mutually_exclusive_group()
    submission_options.add_argument(
        "--kaggle", action="store_true", help=f"Also write {SPLIT_SUBMISSION_FILENAME}"
    )
    submission_options.add_argument(
        "--kaggle-refit",
        action="store_true",
        help=f"Train on all labeled transactions and write {REFIT_SUBMISSION_FILENAME}",
    )
    args = parser.parse_args()
    if not DATA_FILE.is_file():
        raise FileNotFoundError(f"Place train_transaction.csv alongside this script: {DATA_FILE}")
    model_columns = ["TransactionDT", *AMOUNT_AND_COUNTS, *CATEGORIES, *TIME_AND_DISTANCE]
    frame = pd.read_csv(DATA_FILE, usecols=[*model_columns, "isFraud", "TransactionID"])

    train_identity = pd.read_csv(DATA_FILE.with_name("train_identity.csv"))

    frame = frame.merge(train_identity, on="TransactionID", how="left", validate="one_to_one")
    times = frame["TransactionDT"]
    if times.isna().any() or not times.is_monotonic_increasing:
        raise ValueError("Expected complete transaction times sorted in CSV order.")

    labeled_end = len(frame)
    if args.kaggle_refit:
        partitions = [slice(0, labeled_end)]
        y_train = frame["isFraud"]
        print(f"Kaggle refit | Training on all {len(y_train):,} labeled transactions", flush=True)
    else:
        # Keep transactions with identical timestamps in the same partition
        train_cutoff, validation_cutoff = times.quantile([0.70, 0.85])
        train_end = int(times.searchsorted(train_cutoff, side="right"))
        validation_end = int(times.searchsorted(validation_cutoff, side="right"))
        partitions = [
            slice(0, train_end),
            slice(train_end, validation_end),
            slice(validation_end, labeled_end),
        ]
        y_train, y_validation, y_test = [frame["isFraud"].iloc[part] for part in partitions]
        print(
            f"Chronological split | Training {len(y_train):,} | "
            f"Validation {len(y_validation):,} | Held-out test {len(y_test):,}",
            flush=True,
        )

    transaction_files = [DATA_FILE]
    if args.kaggle or args.kaggle_refit:
        kaggle_file = DATA_FILE.with_name("test_transaction.csv")
        kaggle_frame = pd.read_csv(kaggle_file, usecols=[*model_columns, "TransactionID"])
        test_identity = pd.read_csv(kaggle_file.with_name("test_identity.csv"))
        kaggle_frame = kaggle_frame.merge(test_identity, how="left", on="TransactionID", validate="one_to_one")
        kaggle_times = kaggle_frame["TransactionDT"]
        if (kaggle_times.isna().any() or not kaggle_times.is_monotonic_increasing
                or kaggle_times.min() <= times.max()):
            raise ValueError("Expected Kaggle test transactions in chronological order after labeled data.")
        kaggle_ids = kaggle_frame.pop("TransactionID")
        frame = pd.concat([frame, kaggle_frame], ignore_index=True)
        del kaggle_frame
        transaction_files.append(kaggle_file)
        # Score the unlabeled test data in batches to limit peak memory.
        batch_size = 100_000
        partitions.extend(
            slice(start, min(start + batch_size, len(frame)))
            for start in range(labeled_end, len(frame), batch_size)
        )

    continuous_feature_matrices = list(build_numeric_features(frame, partitions, transaction_files)) # get amount and cost features
    binary_feature_matrices = list(build_categorical_features(frame, partitions, transaction_files))
    X_train_binary = binary_feature_matrices[0]
    X_train_continuous = continuous_feature_matrices[0]
    # print(f"Fitting logistic regression on {X_train.shape[1]:,} input columns", flush=True)
    with threadpool_limits(limits=2, user_api="blas"):
        binary_model = BernoulliNB(binarize=None, fit_prior=True)
        continuous_model = GaussianNB()
        binary_model.fit(X_train_binary, y_train)
        continuous_model.fit(X_train_continuous,y_train)
    del X_train_binary
    del X_train_continuous

    if not args.kaggle_refit:
        cont_validation_log = continuous_model.predict_joint_log_proba(continuous_feature_matrices[1])
        discrete_validation_log = binary_model.predict_joint_log_proba(binary_feature_matrices[1])
        combined_validation_scores = combine_nb_predictions(
            discrete_validation_log,
            cont_validation_log,
            binary_model,
            continuous_weight=0.0
        )

        threshold = select_threshold(y_validation, combined_validation_scores)
        validation_metrics, _ = evaluate(y_validation, combined_validation_scores, threshold)

        # Apply the validation threshold as-is to the held-out test scores.
        cont_test_log = continuous_model.predict_joint_log_proba(continuous_feature_matrices[2])
        discrete_test_log = binary_model.predict_joint_log_proba(binary_feature_matrices[2])
        combined_test_scores = combine_nb_predictions(
                    discrete_test_log,
                    cont_test_log,
                    binary_model,
                    continuous_weight=0.5
        )

        test_metrics, test_matrix = evaluate(y_test, combined_test_scores, threshold)
        print(f"Decision threshold selected on validation: {threshold:.6f}")
        results = pd.DataFrame(
            [validation_metrics, test_metrics], index=["Validation", "Held-out test"]
        )
        print(results.round(4).to_string())
        print("\nHeld-out test confusion matrix")
        print(pd.DataFrame(
            test_matrix,
            index=["Actual legitimate", "Actual fraud"],
            columns=["Predicted legitimate", "Predicted fraud"],
        ).to_string())

    if args.kaggle or args.kaggle_refit:
        kaggle_score_parts = []
        kaggle_start = 1 if args.kaggle_refit else 3
        for binary_matrix, cont_matrix in zip(
            binary_feature_matrices[kaggle_start:],
            continuous_feature_matrices[kaggle_start:]
        ):
            assert binary_matrix.shape[0] == cont_matrix.shape[0]
            n_samples = binary_matrix.shape[0]
            cont_log = continuous_model.predict_joint_log_proba(cont_matrix)
            binary_log = binary_model.predict_joint_log_proba(binary_matrix)
            kaggle_score_parts.append(combine_nb_predictions(binary_log, cont_log, binary_model, continuous_weight=0.25))
        
        kaggle_scores = np.concatenate(kaggle_score_parts)
        filename = REFIT_SUBMISSION_FILENAME if args.kaggle_refit else SPLIT_SUBMISSION_FILENAME
        write_submission(kaggle_ids, kaggle_scores, filename)


if __name__ == "__main__":
    main()