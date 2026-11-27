
import pandas as pd
import sqlite3
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parents[1]

# Clean CSV files
CLEAN_DIR = BASE_DIR / "data" / "clean"

# SQLite database path
DB_PATH = BASE_DIR / "data" / "tataplay.db"

# Load clean tables
subscribers = pd.read_csv(CLEAN_DIR / "subscribers.csv")
recharges = pd.read_csv(CLEAN_DIR / "recharges.csv")
plans = pd.read_csv(CLEAN_DIR / "plans.csv")

# Create database and store tables
with sqlite3.connect(DB_PATH) as connection:
    subscribers.to_sql("subscribers", connection, if_exists="replace", index=False)
    recharges.to_sql("recharges", connection, if_exists="replace", index=False)
    plans.to_sql("plans", connection, if_exists="replace", index=False)

    # Verify database tables
    tables = pd.read_sql_query(
        "SELECT name FROM sqlite_master WHERE type='table';",
        connection
    )

    print("Tables created successfully:")
    print(tables)

print("\nDatabase saved at:", DB_PATH)
