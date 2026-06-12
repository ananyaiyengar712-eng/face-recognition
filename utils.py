import sqlite3

# View login logs
def show_logs():
    conn = sqlite3.connect("logs.db")
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM login_logs")
    rows = cursor.fetchall()
    conn.close()
    for row in rows:
        print(row)

# Call this to test
if __name__ == "__main__":
    show_logs()
