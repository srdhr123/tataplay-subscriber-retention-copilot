import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# Load training data only
train = pd.read_csv("data/clean/modelling_table.csv")

# Recreate the original train split
from sklearn.model_selection import train_test_split

target = "churned"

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

X = train[numeric_features + categorical_features]
y = train[target]

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train,
    test_size=0.25,
    stratify=y_train,
    random_state=42
)

# Preprocessing
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# Logistic Regression
model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(C=100, max_iter=1000))
])

model.fit(X_train, y_train)

# Extract coefficients
feature_names = model.named_steps[
    "preprocessor"
].get_feature_names_out()

coefficients = model.named_steps[
    "model"
].coef_[0]

coef_df = pd.DataFrame({
    "feature": feature_names,
    "coefficient": coefficients
})

coef_df["direction"] = coef_df["coefficient"].apply(
    lambda x: "Positive - higher churn association"
    if x > 0 else "Negative - lower churn association"
)

coef_df["absolute_coefficient"] = coef_df[
    "coefficient"
].abs()

coef_df = coef_df.sort_values(
    "absolute_coefficient",
    ascending=False
)

print("\nTOP 10 LOGISTIC REGRESSION COEFFICIENTS")
print(coef_df.head(10).to_string(index=False))

coef_df.to_csv(
    "outputs/logistic_coefficients.csv",
    index=False
)

print("\nSaved outputs/logistic_coefficients.csv")