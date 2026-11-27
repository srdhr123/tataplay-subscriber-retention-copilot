
import pandas as pd
from pathlib import Path

# Project folder location
BASE_DIR = Path(__file__).resolve().parents[1]

# Input and output file paths
INPUT_FILE = BASE_DIR / "data" / "raw" / "subscribers.csv"
OUTPUT_FILE = BASE_DIR / "data" / "clean" / "subscribers.csv"

# Load original subscriber data
df = pd.read_csv(INPUT_FILE)

print("Original shape:", df.shape)

# 1. Remove exact duplicate rows
df = df.drop_duplicates()

# 2. Standardize city names
city_mapping = {
    "madras": "Chennai",
    "chennai": "Chennai",
    "bombay": "Mumbai",
    "mumbai": "Mumbai",
    "bangalore": "Bengaluru",
    "bengaluru": "Bengaluru",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "hyd": "Hyderabad",
    "hyderabad": "Hyderabad",
    "pune": "Pune",
    "calcutta": "Kolkata",
    "kolkata": "Kolkata"
}

df["city"] = (
    df["city"].str.strip().str.lower().map(city_mapping)
)

# 3. Normalize auto_renew values
renew_mapping = {
    "yes": "Yes",
    "y": "Yes",
    "no": "No",
    "n": "No"
}

df["auto_renew"] = (
    df["auto_renew"]
    .astype("string")
    .str.strip()
    .str.lower()
    .map(renew_mapping)
)

# 4. Convert age to numeric
df["age"] = pd.to_numeric(df["age"], errors="coerce")

# Set invalid ages outside 10–100 to missing
df.loc[(df["age"] < 10) | (df["age"] > 100), "age"] = pd.NA

# 5. Save cleaned data
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_FILE, index=False)

# 6. Display cleaning results
print("\n--- CLEANING RESULTS ---")
print("Cleaned shape:", df.shape)
print("Duplicate rows:", df.duplicated().sum())
print("Unique subscriber IDs:", df["subscriber_id"].nunique())
print("Unique cities:", sorted(df["city"].dropna().unique()))
print("Auto renew values:", df["auto_renew"].value_counts(dropna=False))
print("Missing ages:", df["age"].isna().sum())
print("\nSaved file:", OUTPUT_FILE)
