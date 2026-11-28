
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# Load datasets
train = pd.read_csv("data/clean/train.csv")
validation = pd.read_csv("data/clean/validation.csv")

# Define features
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

# Prepare X and y
X_train = train[feature_columns]
y_train = train["churned"]

X_validation = validation[feature_columns]
y_validation = validation["churned"]

# Build preprocessing pipeline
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

# Majority-class baseline: always predict "stays" (0)
baseline_predictions = [0] * len(y_validation)

print("\nMAJORITY CLASS BASELINE")
print("Accuracy:", round(accuracy_score(y_validation, baseline_predictions), 3))
print("Churn F1:", round(f1_score(y_validation, baseline_predictions, zero_division=0), 3))

# Logistic Regression
logistic_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])

logistic_model.fit(X_train, y_train)
logistic_predictions = logistic_model.predict(X_validation)

print("\nLOGISTIC REGRESSION")
print("Accuracy:", round(accuracy_score(y_validation, logistic_predictions), 3))
print("Precision:", round(precision_score(y_validation, logistic_predictions, zero_division=0), 3))
print("Recall:", round(recall_score(y_validation, logistic_predictions, zero_division=0), 3))
print("F1:", round(f1_score(y_validation, logistic_predictions, zero_division=0), 3))

# Unrestricted Decision Tree
tree_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", DecisionTreeClassifier(random_state=42))
])

tree_model.fit(X_train, y_train)

tree_train_predictions = tree_model.predict(X_train)
tree_validation_predictions = tree_model.predict(X_validation)

print("\nDECISION TREE")
print("Training Accuracy:", round(accuracy_score(y_train, tree_train_predictions), 3))
print("Validation F1:", round(f1_score(y_validation, tree_validation_predictions), 3))

# Default Random Forest
forest_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(n_estimators=100, random_state=42))
])

forest_model.fit(X_train, y_train)

forest_train_predictions = forest_model.predict(X_train)
forest_validation_predictions = forest_model.predict(X_validation)

print("\nRANDOM FOREST")
print("Training Accuracy:", round(accuracy_score(y_train, forest_train_predictions), 3))
print("Validation F1:", round(f1_score(y_validation, forest_validation_predictions), 3))
