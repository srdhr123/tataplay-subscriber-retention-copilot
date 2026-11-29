
"""Part C - Analyse correlations between viewing features."""

import pandas as pd


def main():
    """Calculate and display the viewing-feature correlation matrix."""

    df = pd.read_csv("data/clean/subscribers.csv")

    features = [
        "hours_watched_per_week",
        "hd_hours_per_week",
        "sports_hours_per_week",
        "channels_watched"
    ]

    correlation = df[features].corr()

    print("Correlation Matrix:")
    print(correlation.round(3).to_string())

    print("\nPairs with absolute correlation above 0.9:")

    for i in range(len(features)):
        for j in range(i + 1, len(features)):
            value = correlation.iloc[i, j]

            if abs(value) > 0.9:
                print(
                    f"{features[i]} and {features[j]}: "
                    f"{value:.3f}"
                )


if __name__ == "__main__":
    main()
