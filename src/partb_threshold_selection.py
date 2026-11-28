
import pandas as pd
import numpy as np

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

import joblib

# Load datasets
train = pd.read_csv("data/clean/train.csv")
validation = pd.read_csv("data/clean/validation.csv")

# Approved features
numeric_features = [
    "tenure_months", "age", "add_on_count",
    "monthly_recharge_inr", "hours_watched_per_week",
    "hd_hours_per_week", "sports_hours_per_week",
    "channels_watched", "support_calls_90d",
    "n_success_6m", "n_failed_6m", "recency_days"
]

categorical_features = [
    "city", "plan_id", "payment_mode", "auto_renew"
]

feature_columns = numeric_features + categorical_features

X_train = train[feature_columns]
y_train = train["churned"]

X_validation = validation[feature_columns]
y_validation = validation["churned"]

# Build preprocessing
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# Import models and tuning configuration
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

logistic_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])

forest_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(random_state=42))
])

# Refit the same tuned models using training rows only
logistic_search = GridSearchCV(
    logistic_pipeline,
    {"model__C": [0.01, 0.1, 1, 10, 100]},
    scoring="f1",
    cv=cv,
    n_jobs=-1
)

forest_search = GridSearchCV(
    forest_pipeline,
    {
        "model__n_estimators": [50, 100, 150],
        "model__max_depth": [3, 4, 5, 6, 8],
        "model__max_features": [3, 4, 5]
    },
    scoring="f1",
    cv=cv,
    n_jobs=-1
)

print("Fitting tuned models...")
logistic_search.fit(X_train, y_train)
forest_search.fit(X_train, y_train)

models = {
    "Logistic Regression": logistic_search.best_estimator_,
    "Random Forest": forest_search.best_estimator_
}

# Cost calculation
FALSE_NEGATIVE_COST = 1200
FALSE_POSITIVE_COST = 300

thresholds = np.round(np.arange(0.10, 0.901, 0.05), 2)

all_results = []

for model_name, model in models.items():

    probabilities = model.predict_proba(X_validation)[:, 1]

    model_results = []

    for threshold in thresholds:

        predictions = (probabilities >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_validation,
            predictions,
            labels=[0, 1]
        ).ravel()

        cost = (
            FALSE_NEGATIVE_COST * fn
            + FALSE_POSITIVE_COST * fp
        )

        model_results.append({
            "model": model_name,
            "threshold": threshold,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
            "cost_inr": cost,
            "precision": precision_score(
                y_validation, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_validation, predictions, zero_division=0
            ),
            "f1": f1_score(
                y_validation, predictions, zero_division=0
            )
        })

    results_df = pd.DataFrame(model_results)

    best_row = results_df.loc[results_df["cost_inr"].idxmin()]

    print("\n", model_name)
    print("Best threshold:", best_row["threshold"])
    print("Minimum validation cost: INR", best_row["cost_inr"])
    print("Precision:", round(best_row["precision"], 3))
    print("Recall:", round(best_row["recall"], 3))
    print("F1:", round(best_row["f1"], 3))

    all_results.extend(model_results)

# Save all threshold results
all_results_df = pd.DataFrame(all_results)

all_results_df.to_csv(
    "outputs/threshold_cost_results.csv",
    index=False
)

print("\nAll threshold results saved successfully!")
