import sqlite3

conn = sqlite3.connect("loan_applications.db")

cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS applications(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    phone TEXT,
    age INTEGER,
    income INTEGER,
    loan_amount REAL,
    prediction TEXT
)
""")

conn.commit()
conn.close()