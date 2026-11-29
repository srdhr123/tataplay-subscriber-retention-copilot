
"""
Part C - Task 1: K-means clustering.
Standardise subscriber behaviour and recharge features,
then compare K-means models for K = 2 through 8.
"""

from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def main():
    """Run K-means clustering experiments and save the results."""

    # Load all 2,400 clean subscribers
    df = pd.read_csv("data/clean/subscribers.csv")

    # Select exactly the three required features
    features = [
        "tenure_months",
        "hours_watched_per_week",
        "monthly_recharge_inr"
    ]

    X = df[features]

    # Standardise the features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print("Dataset shape:", df.shape)
    print("Features used:", features)
    print("\nK-means results:")

    results = []

    # Test K values from 2 to 8
    for k in range(2, 9):
        model = KMeans(
            n_clusters=k,
            n_init=10,
            random_state=42
        )

        labels = model.fit_predict(X_scaled)

        inertia = model.inertia_
        silhouette = silhouette_score(X_scaled, labels)

        results.append({
            "K": k,
            "Inertia": inertia,
            "Silhouette Score": silhouette
        })

        print(
            f"K={k}: "
            f"Inertia={inertia:.2f}, "
            f"Silhouette={silhouette:.3f}"
        )

    # Save the results
    results_df = pd.DataFrame(results)

    Path("outputs").mkdir(exist_ok=True)
    results_df.to_csv("outputs/kmeans_results.csv", index=False)

    print("\nResults saved to outputs/kmeans_results.csv")
    print("\nFinal results table:")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
