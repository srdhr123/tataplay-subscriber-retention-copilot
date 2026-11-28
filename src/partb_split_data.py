
import pandas as pd
from sklearn.model_selection import train_test_split

# Load modelling table
df = pd.read_csv("data/clean/modelling_table.csv")

# Separate target
y = df["churned"]

# First split: 80% development, 20% test
development, test = train_test_split(
    df,
    test_size=0.20,
    stratify=y,
    random_state=42
)

# Second split: 75% training, 25% validation
train, validation = train_test_split(
    development,
    test_size=0.25,
    stratify=development["churned"],
    random_state=42
)

# Display dataset sizes
print("TRAINING SET:", train.shape)
print("VALIDATION SET:", validation.shape)
print("TEST SET:", test.shape)

# Display churn distribution
for name, data in [
    ("Training", train),
    ("Validation", validation),
    ("Test", test)
]:
    print(f"\n{name} churn distribution:")
    print(data["churned"].value_counts().sort_index())
    print(
        "Churn percentage:",
        round(data["churned"].mean() * 100, 2), "%"
    )

# Save the splits
train.to_csv("data/clean/train.csv", index=False)
validation.to_csv("data/clean/validation.csv", index=False)
test.to_csv("data/clean/test.csv", index=False)

print("\nAll three datasets saved successfully!")
