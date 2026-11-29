
"""
Part C - Task 2: Profile and name K-means segments.
"""

from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def main():
    """Fit K=4, profile each segment and save subscriber assignments."""

    df = pd.read_csv("data/clean/subscribers.csv")

    features = [
        "tenure_months",
        "hours_watched_per_week",
        "monthly_recharge_inr"
    ]

    X = df[features]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(
        n_clusters=4,
        n_init=10,
        random_state=42
    )

    df["segment_id"] = kmeans.fit_predict(X_scaled)

    # Profile each segment
    profile = df.groupby("segment_id").agg(
        subscriber_count=("subscriber_id", "count"),
        mean_tenure=("tenure_months", "mean"),
        mean_weekly_hours=("hours_watched_per_week", "mean"),
        mean_monthly_recharge=("monthly_recharge_inr", "mean"),
        churn_rate=("churned", "mean")
    ).reset_index()

    # Give business names based on measured profiles
    highest_churn = profile.loc[profile["churn_rate"].idxmax(), "segment_id"]
    highest_recharge = profile.loc[
        profile["mean_monthly_recharge"].idxmax(), "segment_id"
    ]

    names = {}

    for _, row in profile.iterrows():
        segment_id = int(row["segment_id"])

        if segment_id == highest_churn:
            names[segment_id] = "At-Risk"
        elif segment_id == highest_recharge:
            names[segment_id] = "Premium"
        elif row["mean_tenure"] < 30:
            names[segment_id] = "Budget Viewers"
        else:
            names[segment_id] = "Loyal Regulars"    

    profile["segment_name"] = profile["segment_id"].map(names)

    df["segment_name"] = df["segment_id"].map(names)

    # Save required subscriber-level assignments
    Path("outputs").mkdir(exist_ok=True)

    df[["subscriber_id", "segment_id", "segment_name"]].to_csv(
        "outputs/segments.csv",
        index=False
    )

    print("\nK=4 Segment Profile:")
    print(profile.round(3).to_string(index=False))

    print("\nSaved: outputs/segments.csv")
    print("Rows saved:", len(df))


if __name__ == "__main__":
    main()
