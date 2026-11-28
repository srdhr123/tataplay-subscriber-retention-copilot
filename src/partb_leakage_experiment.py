
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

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

# Leakage features
leakage_numeric = ["next_cycle_recharge_inr"]
leakage_categorical = ["closure_request_logged"]

# Function to build and evaluate a model
def evaluate_model(numeric_cols, categorical_cols, experiment_name):

    feature_columns = numeric_cols + categorical_cols

    X_train = train[feature_columns]
    y_train = train["churned"]

    X_validation = validation[feature_columns]
    y_validation = validation["churned"]

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, numeric_cols),
        ("cat", categorical_transformer, categorical_cols)
    ])

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)
    predictions = model.predict(X_validation)

    accuracy = accuracy_score(y_validation, predictions)
    f1 = f1_score(y_validation, predictions)

    print("\n", experiment_name)
    print("Accuracy:", round(accuracy, 3))
    print("Churn F1:", round(f1, 3))

    return accuracy, f1


# Experiment 1: Without leakage
print("\n========== WITHOUT LEAKAGE ==========")

normal_accuracy, normal_f1 = evaluate_model(
    numeric_features,
    categorical_features,
    "Model without leakage"
)

# Experiment 2: With leakage
print("\n========== WITH LEAKAGE ==========")

leaky_accuracy, leaky_f1 = evaluate_model(
    numeric_features + leakage_numeric,
    categorical_features + leakage_categorical,
    "Model with leakage"
)

# Comparison
comparison = pd.DataFrame([
    {
        "experiment": "Without leakage",
        "accuracy": normal_accuracy,
        "churn_f1": normal_f1
    },
    {
        "experiment": "With leakage",
        "accuracy": leaky_accuracy,
        "churn_f1": leaky_f1
    }
])

print("\n========== COMPARISON ==========")
print(comparison.to_string(index=False))

comparison.to_csv(
    "outputs/leakage_experiment_results.csv",
    index=False
)

print("\nResults saved successfully!")
