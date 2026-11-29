
"""
Part C - Compare coefficient stability for Linear Regression and Ridge.
"""

import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


def main():
    """Compare coefficient variation across five training subsamples."""

    df = pd.read_csv("data/clean/subscribers.csv")

    active = df[df["churned"] == 0].copy()

    features = [
        "monthly_recharge_inr",
        "tenure_months",
        "hours_watched_per_week",
        "hd_hours_per_week",
        "sports_hours_per_week",
        "channels_watched",
        "support_calls_90d"
    ]

    X = active[features]
    y = active["next_cycle_recharge_inr"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    linear_coefficients = []
    ridge_coefficients = []

    # Five random 80% subsamples
    for k in range(5):
        X_sample = X_train.sample(frac=0.8, random_state=k)
        y_sample = y_train.loc[X_sample.index]

        linear_model = Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearRegression())
        ])

        ridge_model = Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=30))
        ])

        linear_model.fit(X_sample, y_sample)
        ridge_model.fit(X_sample, y_sample)

        # hours_watched_per_week is at index 2
        linear_coefficients.append(
            linear_model.named_steps["model"].coef_[2]
        )

        ridge_coefficients.append(
            ridge_model.named_steps["model"].coef_[2]
        )

    linear_std = np.std(linear_coefficients, ddof=0)
    ridge_std = np.std(ridge_coefficients, ddof=0)

    print("Linear Regression coefficients:")
    print(np.round(linear_coefficients, 4))

    print("\nRidge coefficients:")
    print(np.round(ridge_coefficients, 4))

    print("\nPopulation standard deviation (ddof=0):")
    print("Linear Regression:", round(linear_std, 4))
    print("Ridge:", round(ridge_std, 4))


if __name__ == "__main__":
    main()
