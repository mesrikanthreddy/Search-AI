import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Tuple

DB_PATH = Path(__file__).parent / "idp.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT NOT NULL,
    uploaded_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    chunk_text TEXT NOT NULL
);
"""


@contextmanager
def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)  # idempotent -- self-heals if idp.db was deleted/replaced externally
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with get_connection():
        pass


def insert_document(filename: str) -> int:
    with get_connection() as conn:
        cursor = conn.execute(
            "INSERT INTO documents (filename, uploaded_at) VALUES (?, ?)",
            (filename, datetime.now(timezone.utc).isoformat()),
        )
        return cursor.lastrowid


def insert_chunks(document_id: int, chunk_texts: List[str]) -> None:
    with get_connection() as conn:
        conn.executemany(
            "INSERT INTO chunks (document_id, chunk_index, chunk_text) VALUES (?, ?, ?)",
            [(document_id, idx, text) for idx, text in enumerate(chunk_texts)],
        )


def list_documents() -> List[dict]:
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT d.id, d.filename, d.uploaded_at, COUNT(c.id) as chunk_count
            FROM documents d
            LEFT JOIN chunks c ON c.document_id = d.id
            GROUP BY d.id
            ORDER BY d.uploaded_at DESC
            """
        ).fetchall()
        return [
            {"id": row[0], "filename": row[1], "uploaded_at": row[2], "chunk_count": row[3]}
            for row in rows
        ]


def delete_document(document_id: int) -> bool:
    with get_connection() as conn:
        cursor = conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))
        return cursor.rowcount > 0


def get_all_chunks() -> List[Tuple[int, str, str]]:
    """Returns (document_id, filename, chunk_text) for every chunk."""
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT c.document_id, d.filename, c.chunk_text
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            """
        ).fetchall()
        return [(row[0], row[1], row[2]) for row in rows]
