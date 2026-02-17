import sqlite3

DB_PATH = "feedback.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS feedback (
            user_id INTEGER,
            movie_title TEXT,
            feedback INTEGER,
            PRIMARY KEY (user_id, movie_title)
        )
    """)

    conn.commit()
    conn.close()


def save_feedback(user_id: int, movie_title: str, feedback: int):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.execute("""
        INSERT OR REPLACE INTO feedback (user_id, movie_title, feedback)
        VALUES (?, ?, ?)
    """, (user_id, movie_title, feedback))

    conn.commit()
    conn.close()


def get_user_feedback(user_id: int):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.execute("""
        SELECT movie_title, feedback
        FROM feedback
        WHERE user_id = ?
    """, (user_id,))

    rows = cur.fetchall()
    conn.close()

    return {title: val for title, val in rows}
