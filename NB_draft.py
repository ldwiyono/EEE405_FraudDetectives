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
    frame = pd.read_csv(DATA_FILE, usecols=[*model_columns, "isFraud"])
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
