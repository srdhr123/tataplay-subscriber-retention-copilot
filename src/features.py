
"""
Shared feature engineering for Part B and the Retention Copilot.
"""

import pandas as pd


CUTOFF_DATE = "2026-03-31"
START_DATE = "2025-10-01"

NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days"
]

CATEGORICAL_FEATURES = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_recharge_features(subscribers, recharges):
    """
    Calculate six-month successful and failed recharge counts
    and days since the latest successful recharge.
    """
    cutoff = pd.Timestamp(CUTOFF_DATE)
    start_date = pd.Timestamp(START_DATE)

    history = recharges.copy()
    history["recharge_date"] = pd.to_datetime(
        history["recharge_date"]
    )

    history = history[
        (history["recharge_date"] >= start_date)
        & (history["recharge_date"] <= cutoff)
    ].copy()

    history["is_success"] = (
        history["status"] == "success"
    ).astype(int)

    history["is_failed"] = (
        history["status"] == "failed"
    ).astype(int)

    counts = history.groupby("subscriber_id").agg(
        n_success_6m=("is_success", "sum"),
        n_failed_6m=("is_failed", "sum")
    ).reset_index()

    last_success = (
        history[history["status"] == "success"]
        .groupby("subscriber_id")["recharge_date"]
        .max()
    )

    counts["recency_days"] = (
        cutoff - counts["subscriber_id"].map(last_success)
    ).dt.days

    features = subscribers[["subscriber_id"]].merge(
        counts,
        on="subscriber_id",
        how="left"
    )

    features[["n_success_6m", "n_failed_6m"]] = (
        features[["n_success_6m", "n_failed_6m"]]
        .fillna(0)
        .astype(int)
    )

    return features


def build_model_features(subscribers, recharges):
    """
    Combine subscriber data and recharge features into
    the complete model feature table.
    """
    recharge_features = build_recharge_features(
        subscribers,
        recharges
    )

    model_data = subscribers.merge(
        recharge_features,
        on="subscriber_id",
        how="left",
        validate="one_to_one"
    )

    model_data[["n_success_6m", "n_failed_6m"]] = (
        model_data[["n_success_6m", "n_failed_6m"]]
        .fillna(0)
        .astype(int)
    )

    return model_data
