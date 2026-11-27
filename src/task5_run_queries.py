
import sqlite3
import pandas as pd
from pathlib import Path
import re

BASE_DIR = Path(__file__).resolve().parents[1]

DB_PATH = BASE_DIR / "data" / "tataplay.db"
SQL_PATH = BASE_DIR / "sql" / "queries.sql"

# Read all four SQL queries
sql_text = SQL_PATH.read_text(encoding="utf-8")

query_blocks = re.split(r"(?=-- Q[1-4]:)", sql_text)

queries = {}
for block in query_blocks:
    block = block.strip()

    if not block.startswith("-- Q"):
        continue

    title = block.splitlines()[0].replace("-- ", "")
    sql = "\n".join(block.splitlines()[1:]).strip()

    queries[title] = sql.rstrip(";")

# Connect to SQLite
with sqlite3.connect(DB_PATH) as connection:

    # Q1: Revenue by plan
    print("\n========== Q1: REVENUE BY PLAN ==========")
    q1 = pd.read_sql_query(queries["Q1: Revenue by plan"], connection)
    print(q1.to_string(index=False))

    # Verify Premium revenue using pandas groupby
    subscribers = pd.read_sql_query(
        "SELECT subscriber_id, plan_id FROM subscribers", connection
    )
    plans = pd.read_sql_query(
        "SELECT plan_id, plan_name FROM plans", connection
    )
    recharges = pd.read_sql_query(
        "SELECT subscriber_id, amount_inr FROM recharges "
        "WHERE status = 'success'", connection
    )

    check = (
        recharges
        .merge(subscribers, on="subscriber_id")
        .merge(plans, on="plan_id")
        .groupby("plan_name")["amount_inr"]
        .sum()
    )

    print("\nPandas groupby verification:")
    print("Premium revenue:", check["Premium"])

    # Q2: Never successfully recharged
    print("\n========== Q2: NEVER SUCCESSFULLY RECHARGED ==========")
    q2 = pd.read_sql_query(queries["Q2: Subscribers who never successfully recharged"], connection)
    print(q2.to_string(index=False))
    print("\nTotal subscribers:", len(q2))
    print("Tenure 0:", (q2["tenure_months"] == 0).sum())

    # Q3: City ranking
    print("\n========== Q3: CITY RANKING ==========")
    q3 = pd.read_sql_query(queries["Q3: Ranking subscribers within each city"], connection)

    print("\nSubscribers with RANK = 1 by city:")
    print(
        q3[q3["rank_position"] == 1]
        .groupby("city")["subscriber_id"]
        .count()
        .to_string()
    )

    print("\nKolkata first four rows:")
    print(
        q3[q3["city"] == "Kolkata"]
        .head(4)
        .to_string(index=False)
    )

    print("\nROW_NUMBER = 1 count by city:")
    print(
        q3[q3["row_number_position"] == 1]
        .groupby("city")["subscriber_id"]
        .count()
        .to_string()
    )

    # Q4: Running total
    print("\n========== Q4: RUNNING TOTAL ==========")
    q4 = pd.read_sql_query(queries["Q4: Running total for subscriber TP00010"], connection)
    print(q4.to_string(index=False))

    print("\nNumber of successful recharges:", len(q4))
    if not q4.empty:
        print("Final running total:", q4["running_total"].iloc[-1])
