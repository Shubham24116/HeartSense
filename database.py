import hashlib
import json
import secrets
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATABASE_PATH = ROOT / "heart_sense.db"


class ClosingConnection(sqlite3.Connection):
    def __exit__(self, exception_type, exception, traceback):
        try:
            return super().__exit__(exception_type, exception, traceback)
        finally:
            self.close()


def connect():
    connection = sqlite3.connect(
        DATABASE_PATH,
        timeout=10,
        factory=ClosingConnection,
    )
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize_database():
    with connect() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                user_id INTEGER PRIMARY KEY AUTOINCREMENT,
                id INTEGER UNIQUE,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                age INTEGER,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS assessments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                assessment_date TEXT NOT NULL,
                input_data TEXT NOT NULL,
                prediction_result TEXT NOT NULL,
                model_version TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS sessions (
                session_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                token_hash TEXT NOT NULL UNIQUE,
                expires_at TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_assessment_user
            ON assessments(user_id, assessment_date DESC);
            """
        )
        user_columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(users)")
        }
        if "age" not in user_columns:
            connection.execute("ALTER TABLE users ADD COLUMN age INTEGER")
        if "id" not in user_columns:
            connection.execute("ALTER TABLE users ADD COLUMN id INTEGER")
            connection.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_users_id ON users(id)")
            connection.execute("UPDATE users SET id = user_id WHERE id IS NULL")


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def create_user(full_name, email, password_hash, age=None):
    with connect() as connection:
        cursor = connection.execute(
            """
            INSERT INTO users (full_name, email, password_hash, age, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (full_name.strip(), email.strip().lower(), password_hash, age, utc_now()),
        )
        user_id = cursor.lastrowid
        connection.execute("UPDATE users SET id = ? WHERE user_id = ?", (user_id, user_id))
        return user_id


def get_user_by_email(email):
    with connect() as connection:
        row = connection.execute(
            "SELECT * FROM users WHERE email = ? COLLATE NOCASE",
            (email.strip().lower(),),
        ).fetchone()
        return dict(row) if row else None


def get_user_by_id(user_id):
    with connect() as connection:
        row = connection.execute("SELECT * FROM users WHERE user_id = ?", (int(user_id),)).fetchone()
        return dict(row) if row else None


def create_session(user_id):
    token = secrets.token_urlsafe(32)
    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    expires_at = (datetime.now(timezone.utc) + timedelta(days=7)).isoformat(timespec="seconds")
    with connect() as connection:
        connection.execute(
            "INSERT INTO sessions (user_id, token_hash, expires_at, created_at) VALUES (?, ?, ?, ?)",
            (int(user_id), token_hash, expires_at, utc_now()),
        )
    return token


def get_authenticated_user(token):
    if not token:
        return None
    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    with connect() as connection:
        row = connection.execute(
            """
            SELECT u.*
            FROM sessions s
            JOIN users u ON u.user_id = s.user_id
            WHERE s.token_hash = ? AND s.expires_at > ?
            """,
            (token_hash, utc_now()),
        ).fetchone()
        return dict(row) if row else None


def delete_session(token):
    if not token:
        return
    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    with connect() as connection:
        connection.execute("DELETE FROM sessions WHERE token_hash = ?", (token_hash,))


def save_assessment(user_id, inputs, prediction_output, model_version):
    with connect() as connection:
        cursor = connection.execute(
            """
            INSERT INTO assessments
            (user_id, assessment_date, input_data, prediction_result, model_version)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                int(user_id),
                utc_now(),
                json.dumps(inputs, ensure_ascii=False),
                json.dumps(prediction_output, ensure_ascii=False),
                str(model_version),
            ),
        )
        return cursor.lastrowid


def get_assessments(user_id):
    with connect() as connection:
        rows = connection.execute(
            """
            SELECT
                id AS assessment_id,
                user_id,
                assessment_date,
                input_data AS assessment_inputs,
                prediction_result AS prediction_output,
                model_version
            FROM assessments
            WHERE user_id = ?
            ORDER BY assessment_date DESC, id DESC
            """,
            (int(user_id),),
        ).fetchall()
    return [
        {
            **dict(row),
            "assessment_inputs": json.loads(row["assessment_inputs"]),
            "prediction_output": json.loads(row["prediction_output"]),
        }
        for row in rows
    ]


def get_assessment(user_id, assessment_id):
    with connect() as connection:
        row = connection.execute(
            """
            SELECT
                id AS assessment_id,
                user_id,
                assessment_date,
                input_data AS assessment_inputs,
                prediction_result AS prediction_output,
                model_version
            FROM assessments
            WHERE user_id = ? AND id = ?
            """,
            (int(user_id), int(assessment_id)),
        ).fetchone()
    if not row:
        return None
    result = dict(row)
    result["assessment_inputs"] = json.loads(result["assessment_inputs"])
    result["prediction_output"] = json.loads(result["prediction_output"])
    return result


def delete_assessment(user_id, assessment_id):
    with connect() as connection:
        cursor = connection.execute(
            "DELETE FROM assessments WHERE user_id = ? AND id = ?",
            (int(user_id), int(assessment_id)),
        )
        return cursor.rowcount > 0


def delete_all_assessments(user_id):
    with connect() as connection:
        cursor = connection.execute(
            "DELETE FROM assessments WHERE user_id = ?",
            (int(user_id),),
        )
        return cursor.rowcount
