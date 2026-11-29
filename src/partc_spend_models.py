
"""
Part C - Predict next-cycle recharge using Linear, Ridge and Lasso.
"""

import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


def main():
    """Train and evaluate three spend prediction models."""

    df = pd.read_csv("data/clean/subscribers.csv")

    # Use only subscribers who did not churn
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

    # Split into training and testing data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    print("Training rows:", len(X_train))
    print("Testing rows:", len(X_test))

    # Linear Regression
    linear_model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])

    linear_model.fit(X_train, y_train)

    # Ridge and Lasso alpha search
    alpha_values = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

    ridge_search = GridSearchCV(
        Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge())
        ]),
        param_grid={"model__alpha": alpha_values},
        cv=5,
        scoring="r2"
    )

    lasso_search = GridSearchCV(
        Pipeline([
            ("scaler", StandardScaler()),
            ("model", Lasso(max_iter=10000))
        ]),
        param_grid={"model__alpha": alpha_values},
        cv=5,
        scoring="r2"
    )

    ridge_search.fit(X_train, y_train)
    lasso_search.fit(X_train, y_train)

    models = {
        "Linear Regression": linear_model,
        "Ridge": ridge_search.best_estimator_,
        "Lasso": lasso_search.best_estimator_
    }

    print("\nBest alpha values:")
    print("Ridge:", ridge_search.best_params_)
    print("Ridge CV R2:", round(ridge_search.best_score_, 5))
    print("Lasso:", lasso_search.best_params_)
    print("Lasso CV R2:", round(lasso_search.best_score_, 5))

    # Evaluate all models on the same test set
    print("\nTest results:")

    for name, model in models.items():
        predictions = model.predict(X_test)

        r2 = r2_score(y_test, predictions)
        mae = mean_absolute_error(y_test, predictions)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))

        print(
            f"{name}: "
            f"R2={r2:.5f}, "
            f"MAE={mae:.2f}, "
            f"RMSE={rmse:.2f}"
        )

    # Display Lasso coefficients
    lasso_model = lasso_search.best_estimator_
    coefficients = lasso_model.named_steps["model"].coef_

    print("\nLasso coefficients:")
    for feature, coefficient in zip(features, coefficients):
        print(f"{feature}: {coefficient:.6f}")

    print("\nExactly zero Lasso coefficients:")
    for feature, coefficient in zip(features, coefficients):
        if coefficient == 0:
            print(feature)


if __name__ == "__main__":
    main()
