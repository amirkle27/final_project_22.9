import sqlite3
import pandas as pd

DB_PATH = "ml_server.db"  # ודא שזה הנתיב הנכון לקובץ אצלך

# פונקציה כללית שמדפיסה טבלה
def print_table(table_name: str):
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query(f"SELECT * FROM {table_name};", conn)
        print(f"\n=== {table_name.upper()} ({len(df)} rows) ===")
        print(df)

# הדפס את כל הטבלאות
for t in ["users", "models", "usage_logs"]:
    print_table(t)
