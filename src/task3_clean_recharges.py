
import pandas as pd
from pathlib import Path

# Project folder
BASE_DIR = Path(__file__).resolve().parents[1]

# File paths
RECHARGE_FILE = BASE_DIR / "data" / "raw" / "recharges.csv"
SUBSCRIBER_FILE = BASE_DIR / "data" / "clean" / "subscribers.csv"
OUTPUT_FILE = BASE_DIR / "data" / "clean" / "recharges.csv"

# Load data
recharges = pd.read_csv(RECHARGE_FILE)
subscribers = pd.read_csv(SUBSCRIBER_FILE)

print("Original recharge shape:", recharges.shape)

# 1. Remove exact duplicate rows
recharges = recharges.drop_duplicates()

# 2. Remove records with unknown subscriber IDs
valid_ids = set(subscribers["subscriber_id"])
recharges = recharges[
    recharges["subscriber_id"].isin(valid_ids)
].copy()

# 3. Convert status to lowercase
recharges["status"] = (
    recharges["status"].astype("string").str.strip().str.lower()
)

# 4. Convert amount_inr to numeric
# First, identify amounts written like "INR 499"
amount_text = recharges["amount_inr"].astype("string").str.strip()

inr_mask = amount_text.str.match(
    r"^INR\s*[\d,.]+$", case=False, na=False
)

# Convert normal numeric amounts
recharges["amount_inr"] = pd.to_numeric(
    amount_text.str.replace(",", "", regex=False)
                 .str.replace(r"^INR\s*", "", regex=True),
    errors="coerce"
)

# 5. Rebuild INR-prefixed amounts using subscriber monthly recharge
monthly_amounts = subscribers.set_index(
    "subscriber_id"
)["monthly_recharge_inr"]

recharges.loc[inr_mask, "amount_inr"] = (
    recharges.loc[inr_mask, "subscriber_id"]
    .map(monthly_amounts)
)

# 6. Parse recharge dates
recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"], errors="coerce"
)

# 7. Save cleaned data
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
recharges.to_csv(OUTPUT_FILE, index=False)

# 8. Display results
print("\n--- RECHARGE CLEANING RESULTS ---")
print("Cleaned shape:", recharges.shape)
print("Duplicate rows remaining:", recharges.duplicated().sum())
print("Unique recharge IDs:", recharges["recharge_id"].nunique())
print("Missing subscriber IDs:", (~recharges["subscriber_id"].isin(valid_ids)).sum())
print("Non-numeric amounts remaining:", pd.to_numeric(
    recharges["amount_inr"], errors="coerce"
).isna().sum())
print("Date data type:", recharges["recharge_date"].dtype)
print("Status values:", recharges["status"].value_counts(dropna=False))

print("\nSaved file:", OUTPUT_FILE)
