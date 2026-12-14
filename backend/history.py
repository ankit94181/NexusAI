"""Local conversation history; callers choose the database location."""
import sqlite3
from contextlib import closing
from pathlib import Path

class ConversationHistory:
    def __init__(self, path: Path):
        self.path = path

    def connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=10)
        connection.execute('CREATE TABLE IF NOT EXISTS messages (id INTEGER PRIMARY KEY, session_id TEXT NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL)')
        return connection

    def load(self, session_id: str):
        with closing(self.connect()) as connection:
            rows = connection.execute('SELECT role, content FROM messages WHERE session_id = ? ORDER BY id', (session_id,)).fetchall()
        return [{'role': role, 'content': content} for role, content in rows]

    def append_turn(self, session_id: str, user: str, assistant: str):
        with closing(self.connect()) as connection, connection:
            connection.executemany('INSERT INTO messages (session_id, role, content) VALUES (?, ?, ?)', [(session_id, 'user', user), (session_id, 'assistant', assistant)])

    def clear(self, session_id: str):
        with closing(self.connect()) as connection, connection:
            connection.execute('DELETE FROM messages WHERE session_id = ?', (session_id,))
