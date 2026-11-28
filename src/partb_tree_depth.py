
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score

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

X_train = train[feature_columns]
y_train = train["churned"]

X_validation = validation[feature_columns]
y_validation = validation["churned"]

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

# Test tree depths from 1 to 10
results = []

for depth in range(1, 11):

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", DecisionTreeClassifier(
            max_depth=depth,
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)

    train_predictions = model.predict(X_train)
    validation_predictions = model.predict(X_validation)

    train_accuracy = accuracy_score(y_train, train_predictions)
    validation_f1 = f1_score(y_validation, validation_predictions)

    results.append({
        "max_depth": depth,
        "training_accuracy": round(train_accuracy, 3),
        "validation_f1": round(validation_f1, 3)
    })

# Display results
results_df = pd.DataFrame(results)

print("\nDECISION TREE DEPTH EXPERIMENT")
print(results_df.to_string(index=False))

# Identify the best depth
best_row = results_df.loc[results_df["validation_f1"].idxmax()]

print("\nBest depth:", best_row["max_depth"])
print("Best validation F1:", best_row["validation_f1"])

# Save results
results_df.to_csv(
    "outputs/tree_depth_results.csv",
    index=False
)

print("\nResults saved to outputs/tree_depth_results.csv")
