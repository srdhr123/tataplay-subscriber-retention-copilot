
"""
Part C - Manually assign a new subscriber to a K-means segment.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def main():
    """Calculate centroid distances and verify the predicted segment."""

    df = pd.read_csv("data/clean/subscribers.csv")

    features = [
        "tenure_months",
        "hours_watched_per_week",
        "monthly_recharge_inr"
    ]

    X = df[features]

    # Fit the same scaler and K-means model
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(
        n_clusters=4,
        n_init=10,
        random_state=42
    )
    kmeans.fit(X_scaled)

    # New subscriber details
    new_subscriber = pd.DataFrame([{
        "tenure_months": 4,
        "hours_watched_per_week": 15,
        "monthly_recharge_inr": 520
    }])

    # Scale the new subscriber using the fitted scaler
    new_scaled = scaler.transform(new_subscriber)

    # Calculate Euclidean distance to every centroid
    distances = np.linalg.norm(
        kmeans.cluster_centers_ - new_scaled,
        axis=1
    )

    print("Distances to each centroid:")

    for cluster_id, distance in enumerate(distances):
        print(f"Cluster {cluster_id}: {distance:.4f}")

    # Manual nearest-centroid assignment
    manual_cluster = int(np.argmin(distances))

    # Verify with KMeans predict
    predicted_cluster = int(kmeans.predict(new_scaled)[0])

    print("\nManual assignment:", manual_cluster)
    print("KMeans predict:", predicted_cluster)
    print("Assignments agree:", manual_cluster == predicted_cluster)


if __name__ == "__main__":
    main()
