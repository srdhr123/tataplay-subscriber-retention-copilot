import pandas as pd
import joblib

# Load the saved Random Forest pipeline
model = joblib.load("outputs/churn_model.joblib")

# Get the preprocessing and Random Forest steps
preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["model"]

# Get feature names after preprocessing
feature_names = preprocessor.get_feature_names_out()

# Get feature importance scores
importance = classifier.feature_importances_

# Create a readable table
importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importance
})

importance_df = importance_df.sort_values(
    by="importance",
    ascending=False
)

print("\nTOP 10 FEATURES INFLUENCING CHURN")
print(importance_df.head(10).to_string(index=False))

# Save the complete results
importance_df.to_csv(
    "outputs/random_forest_feature_importance.csv",
    index=False
)

print("\nSaved outputs/random_forest_feature_importance.csv")