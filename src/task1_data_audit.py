
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw"

for filename in ["subscribers.csv", "recharges.csv"]:

    print("\n" + "=" * 60)
    print("DATA AUDIT:", filename)
    print("=" * 60)

    df = pd.read_csv(RAW_DIR / filename)

    print("\nDataset Shape:", df.shape)

    print("\nColumn Data Types:")
    print(df.dtypes)

    print("\nMissing Value Report:")

    report = pd.DataFrame({
        "Data Type": df.dtypes.astype(str),
        "Missing Count": df.isna().sum(),
        "Missing Percentage": (
            df.isna().sum() / len(df) * 100
        ).round(2)
    })

    print(report)

    print("\nExact Duplicate Rows:", df.duplicated().sum())

    if filename == "subscribers.csv":

        print("Distinct Subscriber IDs:",
              df["subscriber_id"].nunique())

        age = pd.to_numeric(df["age"], errors="coerce")

        print("Blank Age:", df["age"].isna().sum())
        print("Invalid Age:",
              ((age < 10) | (age > 100)).sum())

        print("Blank Payment Mode:",
              df["payment_mode"].isna().sum())

        print("Blank Next Cycle Recharge:",
              df["next_cycle_recharge_inr"].isna().sum())

        print("Churned Subscribers:",
              df["churned"].sum())

    else:

        print("Distinct Recharge IDs:",
              df["recharge_id"].nunique())

        amounts = df["amount_inr"].astype(str)
        numeric = amounts.str.fullmatch(r"\d+(\.\d+)?")

        print("Non-numeric Amounts:", (~numeric).sum())

        subs = pd.read_csv(RAW_DIR / "subscribers.csv")

        unknown = ~df["subscriber_id"].isin(
            subs["subscriber_id"]
        )

        print("Unknown Subscriber Records:", unknown.sum())

print("\nRAW DATA AUDIT COMPLETED")
