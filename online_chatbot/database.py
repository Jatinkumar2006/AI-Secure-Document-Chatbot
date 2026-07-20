import sqlite3
import hashlib
import os
import json

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chatbot.db")

def get_connection():
    return sqlite3.connect(DB_PATH)

def init_db():
    conn = get_connection()
    cursor = conn.cursor()
    # Users table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL
        )
    ''')
    # Chats table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS chats (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            sources TEXT,
            debug_chunks TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(username) REFERENCES users(username)
        )
    ''')
    conn.commit()
    conn.close()

def hash_password(password: str) -> str:
    # A simple SHA-256 hash for demonstration
    return hashlib.sha256(password.encode()).hexdigest()

def register_user(username: str, password: str) -> bool:
    conn = get_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(
            "INSERT INTO users (username, password_hash) VALUES (?, ?)",
            (username, hash_password(password))
        )
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False  # Username already exists
    finally:
        conn.close()

def verify_user(username: str, password: str) -> bool:
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT password_hash FROM users WHERE username = ?",
        (username,)
    )
    result = cursor.fetchone()
    conn.close()
    
    if result:
        stored_hash = result[0]
        if stored_hash == hash_password(password):
            return True
    return False

def load_chat_history(username: str) -> list:
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        """SELECT role, content, sources, debug_chunks FROM chats 
           WHERE username = ? ORDER BY timestamp ASC""",
        (username,)
    )
    rows = cursor.fetchall()
    conn.close()
    
    messages = []
    for row in rows:
        role, content, sources_json, debug_chunks_json = row
        messages.append({
            "role": role,
            "content": content,
            "sources": json.loads(sources_json) if sources_json else [],
            "debug_chunks": json.loads(debug_chunks_json) if debug_chunks_json else []
        })
    return messages

def save_chat_message(username: str, role: str, content: str, sources: list = None, debug_chunks: list = None):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        """INSERT INTO chats (username, role, content, sources, debug_chunks)
           VALUES (?, ?, ?, ?, ?)""",
        (username, role, content, 
         json.dumps(sources) if sources else None, 
         json.dumps(debug_chunks) if debug_chunks else None)
    )
    conn.commit()
    conn.close()

def clear_chat_history(username: str):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM chats WHERE username = ?", (username,))
    conn.commit()
    conn.close()

# Initialize the database on import
init_db()
