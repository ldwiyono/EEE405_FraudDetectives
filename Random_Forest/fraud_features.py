"""Transaction-time history and device identity features for the forest."""

import numpy as np
import pandas as pd


CARD_KEY = ["card1", "card2", "card3", "card5", "addr1"]
HISTORY_INPUTS = ["TransactionDT", "TransactionAmt", *CARD_KEY]
HISTORY_COLUMNS = ["prior_count", "seconds_since_prior", "amount_vs_prior_mean"]
RECENT_WINDOWS = {"prior_count_1h": 3600, "prior_count_24h": 86400}
IDENTITY_COLUMNS = ["has_identity", "device_mobile", "device_desktop", "has_device_info"]
FEATURE_COLUMNS = {"history": HISTORY_COLUMNS, "recent": list(RECENT_WINDOWS), "identity": IDENTITY_COLUMNS}


def transaction_history(events, include_recent=False):
    """Compute history from strictly earlier time groups for the same card key."""
    times = events["TransactionDT"]
    if times.isna().any() or not times.is_monotonic_increasing:
        raise ValueError("History requires complete, chronologically sorted transaction times.")

    # card1 identifies the main grouping code. Avoid pooling rows missing it.
    known = events.loc[events["card1"].notna(), HISTORY_INPUTS]
    keys = [*CARD_KEY, "TransactionDT"]
    by_time = known.groupby(keys, sort=False, dropna=False, as_index=False).agg(
        count=("TransactionAmt", "size"), amount=("TransactionAmt", "sum"),
    )
    grouped = by_time.groupby(CARD_KEY, sort=False, dropna=False)
    by_time["prior_count"] = grouped["count"].cumsum() - by_time["count"]
    prior_amount = grouped["amount"].cumsum() - by_time["amount"]
    by_time["prior_mean"] = prior_amount / by_time["prior_count"].where(by_time["prior_count"] > 0)
    by_time["seconds_since_prior"] = grouped["TransactionDT"].diff()
    recent = []
    if include_recent:
        recent = list(RECENT_WINDOWS)
        timestamps = by_time["TransactionDT"].to_numpy()
        counts = by_time["count"].to_numpy()
        window_counts = np.zeros((len(by_time), len(recent)), dtype=np.int64)
        for positions in grouped.indices.values():
            group_times = timestamps[positions]
            prefix = np.r_[0, counts[positions].cumsum()]
            for column, seconds in enumerate(RECENT_WINDOWS.values()):
                start = np.searchsorted(group_times, group_times - seconds, side="left")
                window_counts[positions, column] = prefix[:-1] - prefix[start]
        by_time[recent] = window_counts

    aligned = events[keys].merge(
        by_time[[*keys, "prior_count", "prior_mean", "seconds_since_prior", *recent]],
        on=keys, how="left", sort=False, validate="many_to_one",
    )
    aligned["amount_vs_prior_mean"] = (
        events["TransactionAmt"].to_numpy() / aligned["prior_mean"].where(aligned["prior_mean"] > 0)
    )
    return aligned[HISTORY_COLUMNS + recent].astype(np.float32).set_axis(events.index)


def read_history(path, **options):
    types = {name: np.float64 for name in HISTORY_INPUTS}
    return pd.read_csv(path, usecols=HISTORY_INPUTS, dtype=types, **options)


def identity_features(path, transaction_ids):
    identity = pd.read_csv(path, usecols=["TransactionID", "DeviceType", "DeviceInfo"])
    identity = identity.set_index("TransactionID", verify_integrity=True)
    identity["has_identity"] = True
    matched = identity.reindex(transaction_ids.to_numpy())
    return pd.DataFrame({
        "has_identity": matched["has_identity"].notna().to_numpy(),
        "device_mobile": matched["DeviceType"].eq("mobile").fillna(False).to_numpy(),
        "device_desktop": matched["DeviceType"].eq("desktop").fillna(False).to_numpy(),
        "has_device_info": matched["DeviceInfo"].notna().to_numpy(),
    }, index=transaction_ids.index, dtype=np.float32)


def kaggle_feature_blocks(data, groups):
    """Build aligned features across the labeled and official test files."""
    test_data = data.with_name("test_transaction.csv")
    training, testing = pd.DataFrame(), pd.DataFrame()
    if "history" in groups:
        train_events = read_history(data)
        test_events = read_history(test_data)
        if train_events["TransactionDT"].iloc[-1] >= test_events["TransactionDT"].iloc[0]:
            raise ValueError("Official test history must follow the labeled transactions.")
        history = transaction_history(
            pd.concat([train_events, test_events], ignore_index=True), include_recent="recent" in groups,
        )
        training = history.iloc[:len(train_events)].copy()
        testing = history.iloc[len(train_events):].reset_index(drop=True)
    if "identity" in groups:
        for block, path, split in [(training, data, "train"), (testing, test_data, "test")]:
            ids = pd.read_csv(path, usecols=["TransactionID"])["TransactionID"]
            features = identity_features(data.with_name(f"{split}_identity.csv"), ids)
            block[IDENTITY_COLUMNS] = features
    return training, testing
