
import pandas as pd

# Load cleaned Part A data
subscribers = pd.read_csv("data/clean/subscribers.csv")
recharges = pd.read_csv("data/clean/recharges.csv")

# Define the prediction cutoff and six-month window
cutoff = pd.Timestamp("2026-03-31")
start_date = pd.Timestamp("2025-10-01")

recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"]
)

# Keep only recharges within the observation window
history = recharges[
    (recharges["recharge_date"] >= start_date)
    & (recharges["recharge_date"] <= cutoff)
].copy()

# Count successful and failed recharges
history["is_success"] = (history["status"] == "success").astype(int)
history["is_failed"] = (history["status"] == "failed").astype(int)

counts = history.groupby("subscriber_id").agg(
    n_success_6m=("is_success", "sum"),
    n_failed_6m=("is_failed", "sum")
).reset_index()

# Find each subscriber's latest successful recharge
last_success = (
    history[history["status"] == "success"]
    .groupby("subscriber_id")["recharge_date"]
    .max()
)

counts["recency_days"] = (
    cutoff - counts["subscriber_id"].map(last_success)
).dt.days

# Include all subscribers, even those with no recharge history
features = subscribers[["subscriber_id"]].merge(
    counts,
    on="subscriber_id",
    how="left"
)

# No recharge history means zero observed events
features[["n_success_6m", "n_failed_6m"]] = (
    features[["n_success_6m", "n_failed_6m"]]
    .fillna(0)
    .astype(int)
)

# Keep missing recency for subscribers without successful recharges
# until the required handling rule is confirmed

print("Feature dataset shape:", features.shape)
print("\nFirst five rows:")
print(features.head().to_string(index=False))
print("\nMissing values:")
print(features.isna().sum().to_string())
print("\nTotal successful recharges:", features["n_success_6m"].sum())
print("Total failed recharges:", features["n_failed_6m"].sum())

# Save recharge features
features.to_csv(
    "data/clean/recharge_features.csv",
    index=False
)

print("\nRecharge features saved successfully!")