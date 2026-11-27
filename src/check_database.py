
import sqlite3

connection = sqlite3.connect("data/tataplay.db")

tables = ["subscribers", "recharges", "plans"]

for table in tables:
    print("\nTABLE:", table)

    columns = connection.execute(
        f"PRAGMA table_info({table})"
    ).fetchall()

    for column in columns:
        print(column[1], "-", column[2])

connection.close()
