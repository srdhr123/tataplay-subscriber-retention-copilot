
import pandas as pd
import numpy as np
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

# Load training and test data
train = pd.read_csv("data/clean/train.csv")
test = pd.read_csv("data/clean/test.csv")

# Approved features only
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

X_test = test[feature_columns]
y_test = test["churned"]

# Preprocessing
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

# Random Forest pipeline
forest_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(random_state=42))
])

# Tune on training rows only
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

forest_grid = {
    "model__n_estimators": [50, 100, 150],
    "model__max_depth": [3, 4, 5, 6, 8],
    "model__max_features": [3, 4, 5]
}

forest_search = GridSearchCV(
    forest_pipeline,
    forest_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1
)

print("Fitting selected Random Forest...")
forest_search.fit(X_train, y_train)

best_model = forest_search.best_estimator_

print("Best parameters:", forest_search.best_params_)

# Apply the validation-selected threshold
threshold = 0.30

test_probabilities = best_model.predict_proba(X_test)[:, 1]
test_predictions = (test_probabilities >= threshold).astype(int)

# Confusion matrix
tn, fp, fn, tp = confusion_matrix(
    y_test,
    test_predictions,
    labels=[0, 1]
).ravel()

# Metrics
precision = precision_score(y_test, test_predictions, zero_division=0)
recall = recall_score(y_test, test_predictions, zero_division=0)
f1 = f1_score(y_test, test_predictions, zero_division=0)

total_cost = 1200 * fn + 300 * fp

print("\nFINAL TEST RESULTS")
print("TN:", tn)
print("FP:", fp)
print("FN:", fn)
print("TP:", tp)
print("Precision:", round(precision, 3))
print("Recall:", round(recall, 3))
print("F1:", round(f1, 3))
print("Total cost: INR", total_cost)

# Compare with reference policies
no_action_cost = 1200 * int(y_test.sum())
offer_everyone_cost = 300 * int((y_test == 0).sum())

print("\nREFERENCE POLICY COMPARISON")
print("No action cost: INR", no_action_cost)
print("Offer everyone cost: INR", offer_everyone_cost)
print("Random Forest cost: INR", total_cost)

# Save test scores
test_scores = pd.DataFrame({
    "subscriber_id": test["subscriber_id"],
    "churn_probability": test_probabilities,
    "churned": y_test
})

test_scores.to_csv(
    "outputs/test_scores.csv",
    index=False
)

# Save the selected model
joblib.dump(best_model, "outputs/churn_model.joblib")

# Reload and verify predictions
loaded_model = joblib.load("outputs/churn_model.joblib")

reloaded_probabilities = loaded_model.predict_proba(X_test)[:, 1]
reloaded_predictions = (
    reloaded_probabilities >= threshold
).astype(int)

print("\nMODEL SAVE AND RELOAD CHECK")
print(
    "Probabilities identical:",
    np.array_equal(test_probabilities, reloaded_probabilities)
)
print(
    "Predictions identical:",
    np.array_equal(test_predictions, reloaded_predictions)
)

print("\nSaved outputs/churn_model.joblib")
print("Saved outputs/test_scores.csv")
print("Test score rows:", len(test_scores))
