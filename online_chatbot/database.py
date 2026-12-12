import sqlite3
import hashlib
import hmac
import os
import json

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chatbot.db")

# scrypt parameters (~16 MB memory, fine for Streamlit Cloud)
_SCRYPT_N = 2 ** 14
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_LEN = 32


def get_connection():
    return sqlite3.connect(DB_PATH, timeout=10)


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


# PASSWORD HASHING
def hash_password(password: str) -> str:
    """Salted scrypt hash, stored as 'scrypt$<salt_hex>$<hash_hex>'."""
    salt = os.urandom(16)
    digest = hashlib.scrypt(
        password.encode(), salt=salt,
        n=_SCRYPT_N, r=_SCRYPT_R, p=_SCRYPT_P, dklen=_SCRYPT_LEN,
    )
    return f"scrypt${salt.hex()}${digest.hex()}"


def _legacy_hash(password: str) -> str:
    """Old unsalted SHA-256 (kept only to verify and upgrade existing users)."""
    return hashlib.sha256(password.encode()).hexdigest()


def _check_password(password: str, stored: str) -> bool:
    if stored.startswith("scrypt$"):
        try:
            _, salt_hex, hash_hex = stored.split("$")
            digest = hashlib.scrypt(
                password.encode(), salt=bytes.fromhex(salt_hex),
                n=_SCRYPT_N, r=_SCRYPT_R, p=_SCRYPT_P, dklen=_SCRYPT_LEN,
            )
            return hmac.compare_digest(digest.hex(), hash_hex)
        except Exception:
            return False
    # Legacy SHA-256 hash
    return hmac.compare_digest(_legacy_hash(password), stored)


# USERS
def register_user(username: str, password: str) -> bool:
    username = username.strip()
    if not username or not password:
        return False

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
    username = username.strip()

    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT password_hash FROM users WHERE username = ?",
        (username,)
    )
    result = cursor.fetchone()

    if not result:
        conn.close()
        return False

    stored_hash = result[0]
    ok = _check_password(password, stored_hash)

    # Upgrade old SHA-256 hashes to salted scrypt after a successful login
    if ok and not stored_hash.startswith("scrypt$"):
        cursor.execute(
            "UPDATE users SET password_hash = ? WHERE username = ?",
            (hash_password(password), username)
        )
        conn.commit()

    conn.close()
    return ok


# CHAT HISTORY
def load_chat_history(username: str) -> list:
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        """SELECT role, content, sources, debug_chunks FROM chats
           WHERE username = ? ORDER BY id ASC""",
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
