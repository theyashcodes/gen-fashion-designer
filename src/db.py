"""PostgreSQL (and local SQLite fallback) persistence for users, chats and generated images."""
import base64
import io
import logging
import os
import sqlite3
import tempfile
import uuid
from contextlib import contextmanager
from pathlib import Path

from PIL import Image

from src.auth import hash_password, normalize_email, validate_password, verify_password

_PG_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id SERIAL PRIMARY KEY,
    email TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS chats (
    id SERIAL PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS messages (
    id SERIAL PRIMARY KEY,
    chat_id INTEGER NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    image_b64 TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_chats_user ON chats(user_id, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_messages_chat ON messages(chat_id, id ASC);
"""

_SQLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    email TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS chats (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id INTEGER NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    image_b64 TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_chats_user ON chats(user_id, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_messages_chat ON messages(chat_id, id ASC);
"""


def _pil_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _b64_to_temp_png(b64: str) -> str:
    out_dir = Path(tempfile.gettempdir()) / "gfd_ui"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{uuid.uuid4().hex}.png"
    path.write_bytes(base64.b64decode(b64))
    return str(path)


class Database:
    """Thread-safe PostgreSQL (when DATABASE_URL is set) or SQLite chat store."""

    def __init__(self, database_url: str | None = None, sqlite_path: Path | None = None):
        url = (database_url if database_url is not None else os.environ.get("DATABASE_URL", "")).strip()
        if url.startswith("postgres://"):
            url = "postgresql://" + url[len("postgres://"):]
        self.url = url
        self.backend = "postgres" if url.startswith("postgresql://") else "sqlite"
        if self.backend == "postgres":
            self._pg = self._import_pg()
            logging.info("Using PostgreSQL database backend.")
        else:
            self.sqlite_path = Path(sqlite_path or Path("outputs") / "gfd.db")
            self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
            logging.info("DATABASE_URL not set; using local SQLite at %s", self.sqlite_path)
        self._init_schema()

    @staticmethod
    def _import_pg():
        try:
            import psycopg
            return ("psycopg3", psycopg)
        except ImportError:
            try:
                import psycopg2
                return ("psycopg2", psycopg2)
            except ImportError as err:
                raise RuntimeError(
                    "DATABASE_URL is set to PostgreSQL, but neither 'psycopg' nor 'psycopg2' is installed. "
                    "Install with: pip install 'psycopg[binary]'"
                ) from err

    @contextmanager
    def _conn(self):
        if self.backend == "postgres":
            kind, mod = self._pg
            conn = mod.connect(self.url)
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()
        else:
            conn = sqlite3.connect(self.sqlite_path, check_same_thread=False)
            conn.execute("PRAGMA foreign_keys = ON;")
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def _ph(self) -> str:
        return "%s" if self.backend == "postgres" else "?"

    def _init_schema(self) -> None:
        with self._conn() as conn:
            if self.backend == "postgres":
                cur = conn.cursor()
                for stmt in filter(str.strip, _PG_SCHEMA.split(";")):
                    cur.execute(stmt)
            else:
                conn.executescript(_SQLITE_SCHEMA)

    def register_user(self, email: str, password: str) -> dict:
        """Create a new user account; raises ValueError on invalid input or duplicate email."""
        clean_email = normalize_email(email)
        validate_password(password)
        pw_hash = hash_password(password)
        p = self._ph()
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(f"SELECT id FROM users WHERE email = {p}", (clean_email,))
            if cur.fetchone() is not None:
                raise ValueError("An account with this email already exists.")
            if self.backend == "postgres":
                cur.execute(
                    f"INSERT INTO users (email, password_hash) VALUES ({p}, {p}) RETURNING id",
                    (clean_email, pw_hash),
                )
                uid = cur.fetchone()[0]
            else:
                cur.execute(
                    f"INSERT INTO users (email, password_hash) VALUES ({p}, {p})",
                    (clean_email, pw_hash),
                )
                uid = cur.lastrowid
        return {"id": int(uid), "email": clean_email}

    def authenticate_user(self, email: str, password: str) -> dict | None:
        """Verify email + password; returns user dict or None (generic failure prevents enumeration)."""
        try:
            clean_email = normalize_email(email)
        except ValueError:
            return None
        p = self._ph()
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(f"SELECT id, email, password_hash FROM users WHERE email = {p}", (clean_email,))
            row = cur.fetchone()
        if not row or not verify_password(password or "", row[2]):
            return None
        return {"id": int(row[0]), "email": row[1]}

    def create_chat(self, user_id: int, title: str) -> int:
        """Create a chat owned by user_id and return its id."""
        clean_title = (title or "New Design Chat").strip()[:80] or "New Design Chat"
        p = self._ph()
        with self._conn() as conn:
            cur = conn.cursor()
            if self.backend == "postgres":
                cur.execute(
                    f"INSERT INTO chats (user_id, title) VALUES ({p}, {p}) RETURNING id",
                    (int(user_id), clean_title),
                )
                return int(cur.fetchone()[0])
            cur.execute(
                f"INSERT INTO chats (user_id, title) VALUES ({p}, {p})",
                (int(user_id), clean_title),
            )
            return int(cur.lastrowid)

    def list_chats(self, user_id: int, limit: int = 50) -> list[dict]:
        """Return chats owned by user_id, newest first."""
        p = self._ph()
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                f"SELECT id, title, updated_at FROM chats WHERE user_id = {p} "
                f"ORDER BY updated_at DESC, id DESC LIMIT {p}",
                (int(user_id), int(limit)),
            )
            return [{"id": int(r[0]), "title": r[1], "updated_at": str(r[2])} for r in cur.fetchall()]

    def add_message(self, chat_id: int, user_id: int, role: str, content: str,
                    image: Image.Image | None = None) -> None:
        """Append a message to a chat owned by user_id."""
        p = self._ph()
        img_b64 = _pil_to_b64(image) if image is not None else None
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(f"SELECT 1 FROM chats WHERE id = {p} AND user_id = {p}", (int(chat_id), int(user_id)))
            if cur.fetchone() is None:
                raise PermissionError("Chat not found or access denied.")
            cur.execute(
                f"INSERT INTO messages (chat_id, user_id, role, content, image_b64) "
                f"VALUES ({p}, {p}, {p}, {p}, {p})",
                (int(chat_id), int(user_id), role, content, img_b64),
            )
            cur.execute(
                f"UPDATE chats SET updated_at = CURRENT_TIMESTAMP WHERE id = {p} AND user_id = {p}",
                (int(chat_id), int(user_id)),
            )

    def get_chat_messages(self, chat_id: int, user_id: int) -> list[dict]:
        """Return Gradio Chatbot-ready messages for a chat owned by user_id."""
        p = self._ph()
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(f"SELECT 1 FROM chats WHERE id = {p} AND user_id = {p}", (int(chat_id), int(user_id)))
            if cur.fetchone() is None:
                return []
            cur.execute(
                f"SELECT role, content, image_b64 FROM messages WHERE chat_id = {p} AND user_id = {p} "
                f"ORDER BY id ASC",
                (int(chat_id), int(user_id)),
            )
            out = []
            for role, content, img_b64 in cur.fetchall():
                if img_b64:
                    out.append({"role": role, "content": {"path": _b64_to_temp_png(img_b64)}})
                else:
                    out.append({"role": role, "content": content})
            return out

    def delete_chat(self, chat_id: int, user_id: int) -> None:
        """Delete a chat owned by user_id."""
        p = self._ph()
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(f"DELETE FROM chats WHERE id = {p} AND user_id = {p}", (int(chat_id), int(user_id)))
