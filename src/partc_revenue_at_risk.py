"""
Part C - Calculate revenue at risk and create retention priority list.
"""

import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def main():
    features = [
        "monthly_recharge_inr",
        "tenure_months",
        "hours_watched_per_week",
        "hd_hours_per_week",
        "sports_hours_per_week",
        "channels_watched",
        "support_calls_90d"
    ]

    subscribers = pd.read_csv("data/clean/subscribers.csv")
    scores = pd.read_csv("outputs/test_scores.csv")
    segments = pd.read_csv("outputs/segments.csv")

    # Train the spend model using subscribers who have not churned.
    active = subscribers[subscribers["churned"] == 0].copy()
    X = active[features]
    y = active["next_cycle_recharge_inr"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    ridge_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge())
    ])

    alpha_grid = {
        "model__alpha": [
            0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100
        ]
    }

    search = GridSearchCV(
        ridge_pipeline,
        alpha_grid,
        cv=5,
        scoring="r2"
    )
    search.fit(X_train, y_train)

    best_ridge = search.best_estimator_

    print("Best Ridge alpha:", search.best_params_["model__alpha"])

    # Join test subscribers with their original features.
    priority = scores.merge(
        subscribers[["subscriber_id"] + features],
        on="subscriber_id",
        how="left"
    )

    # Predict next-cycle recharge for all 480 test subscribers.
    priority["predicted_next_recharge_inr"] = best_ridge.predict(
        priority[features]
    )

    # Add segment names.
    priority = priority.merge(
        segments[["subscriber_id", "segment_name"]],
        on="subscriber_id",
        how="left"
    )

    # Calculate revenue at risk.
    priority["revenue_at_risk_inr"] = (
        priority["churn_probability"]
        * priority["predicted_next_recharge_inr"]
    )

    priority = priority.sort_values(
        "revenue_at_risk_inr",
        ascending=False
    ).head(15)

    columns = [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned"
    ]

    priority[columns].to_csv(
        "outputs/retention_priority.csv",
        index=False
    )

    print("\nTop 15 retention priorities:")
    print(priority[columns].to_string(index=False))

    print("\nTotal revenue at risk (top 15):")
    print(round(priority["revenue_at_risk_inr"].sum(), 2))

    print("\nChurned subscribers in top 15:")
    print(int(priority["churned"].sum()))

    print("\nSaved: outputs/retention_priority.csv")


if __name__ == "__main__":
    main()