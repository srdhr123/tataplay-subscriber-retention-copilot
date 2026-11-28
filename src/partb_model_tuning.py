
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import GridSearchCV, StratifiedKFold

# Load training data only
train = pd.read_csv("data/clean/train.csv")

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

# Five-fold stratified cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# -------------------------------
# 1. Logistic Regression tuning
# -------------------------------

logistic_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(max_iter=1000))
])

logistic_grid = {
    "model__C": [0.01, 0.1, 1, 10, 100]
}

logistic_search = GridSearchCV(
    estimator=logistic_pipeline,
    param_grid=logistic_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
    return_train_score=True
)

print("\nTUNING LOGISTIC REGRESSION...")
logistic_search.fit(X_train, y_train)

logistic_best_index = logistic_search.best_index_

print("Best parameters:", logistic_search.best_params_)
print("Best mean CV F1:", round(logistic_search.best_score_, 3))
print(
    "CV F1 standard deviation:",
    round(logistic_search.cv_results_["std_test_score"][logistic_best_index], 3)
)

# -------------------------------
# 2. Random Forest tuning
# -------------------------------

forest_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(random_state=42))
])

forest_grid = {
    "model__n_estimators": [50, 100, 150],
    "model__max_depth": [3, 4, 5, 6, 8],
    "model__max_features": [3, 4, 5]
}

forest_search = GridSearchCV(
    estimator=forest_pipeline,
    param_grid=forest_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
    return_train_score=True
)

print("\nTUNING RANDOM FOREST...")
forest_search.fit(X_train, y_train)

forest_best_index = forest_search.best_index_

print("Best parameters:", forest_search.best_params_)
print("Best mean CV F1:", round(forest_search.best_score_, 3))
print(
    "CV F1 standard deviation:",
    round(forest_search.cv_results_["std_test_score"][forest_best_index], 3)
)

# -------------------------------
# 3. Grid search summary
# -------------------------------

print("\nGRID SEARCH SUMMARY")
print("Logistic Regression combinations: 5")
print("Logistic Regression model fits: 25")
print("Random Forest combinations: 45")
print("Random Forest model fits: 225")

# Save results
logistic_results = pd.DataFrame(logistic_search.cv_results_)
forest_results = pd.DataFrame(forest_search.cv_results_)

logistic_results.to_csv(
    "outputs/logistic_tuning_results.csv",
    index=False
)

forest_results.to_csv(
    "outputs/random_forest_tuning_results.csv",
    index=False
)

print("\nTuning results saved successfully!")
