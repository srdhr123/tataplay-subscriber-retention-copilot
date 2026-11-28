
import pandas as pd

# 1. Load the cleaned subscriber data
subscribers = pd.read_csv("data/clean/subscribers.csv")

# 2. Load the recharge features
recharge_features = pd.read_csv(
    "data/clean/recharge_features.csv"
)

# 3. Join using subscriber_id
model_data = subscribers.merge(
    recharge_features,
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

# 4. Fill missing recharge counts with zero
model_data[["n_success_6m", "n_failed_6m"]] = (
    model_data[["n_success_6m", "n_failed_6m"]]
    .fillna(0)
    .astype(int)
)

# 5. Define the 12 numerical features
numeric_features = [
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

# 6. Define the 4 categorical features
categorical_features = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]

# 7. Save the complete modelling table
model_data.to_csv(
    "data/clean/modelling_table.csv",
    index=False
)

# 8. Display checks
print("Modelling table shape:", model_data.shape)

print("\nNumerical feature count:", len(numeric_features))
print("Categorical feature count:", len(categorical_features))
print("Total model features:", len(numeric_features) + len(categorical_features))

print("\nTarget distribution:")
print(model_data["churned"].value_counts())

print("\nMissing values in modelling table:")
print(model_data.isna().sum().to_string())

print("\nModelling table saved successfully!")
