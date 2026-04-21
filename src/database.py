"""SQLite persistence layer for candidates, jobs, and rankings."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from .config import DATABASE_PATH


def get_connection(db_path: Path = DATABASE_PATH) -> sqlite3.Connection:
    """Open a SQLite connection with dict-like rows."""

    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    return connection


def init_db(db_path: Path = DATABASE_PATH) -> None:
    """Create required database tables."""

    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS candidates (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT,
                candidate_name TEXT,
                email TEXT,
                raw_text TEXT,
                parsed_json TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS job_descriptions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_title TEXT,
                raw_text TEXT,
                parsed_json TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS rankings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id INTEGER,
                candidate_name TEXT,
                email TEXT,
                score REAL,
                shortlist_status TEXT,
                ranking_json TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """
        )


def insert_candidate(profile: Any, db_path: Path = DATABASE_PATH) -> int:
    """Insert a parsed candidate profile."""

    payload = profile.model_dump() if hasattr(profile, "model_dump") else dict(profile)
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO candidates (filename, candidate_name, email, raw_text, parsed_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                payload.get("filename"),
                payload.get("candidate_name"),
                payload.get("email"),
                payload.get("raw_text"),
                json.dumps(payload),
            ),
        )
        return int(cursor.lastrowid)


def insert_job_description(jd: Any, db_path: Path = DATABASE_PATH) -> int:
    """Insert a parsed job description."""

    payload = jd.model_dump() if hasattr(jd, "model_dump") else dict(jd)
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO job_descriptions (job_title, raw_text, parsed_json)
            VALUES (?, ?, ?)
            """,
            (payload.get("job_title"), payload.get("raw_text"), json.dumps(payload)),
        )
        return int(cursor.lastrowid)


def insert_rankings(job_id: int | None, records: list[dict], db_path: Path = DATABASE_PATH) -> None:
    """Persist ranking records."""

    with get_connection(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO rankings (job_id, candidate_name, email, score, shortlist_status, ranking_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    job_id,
                    row.get("candidate_name"),
                    row.get("email"),
                    row.get("score"),
                    row.get("shortlist_status"),
                    json.dumps(row),
                )
                for row in records
            ],
        )


def fetch_recent_rankings(limit: int = 50, db_path: Path = DATABASE_PATH) -> list[dict]:
    """Return recent rankings for quick API inspection."""

    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT ranking_json FROM rankings ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
    return [json.loads(row["ranking_json"]) for row in rows]

