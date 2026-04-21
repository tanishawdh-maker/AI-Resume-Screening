"""Small utility helpers used across the project."""

from __future__ import annotations

import json
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any


def safe_filename(filename: str) -> str:
    """Return a filesystem-friendly filename while preserving extension."""

    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", filename.strip())
    return cleaned or f"uploaded_{datetime.utcnow().strftime('%Y%m%d%H%M%S')}"


def save_uploaded_file(source: Any, destination_dir: Path, filename: str) -> Path:
    """Save a Streamlit/FastAPI upload object or file-like object to disk."""

    destination_dir.mkdir(parents=True, exist_ok=True)
    target = destination_dir / safe_filename(filename)
    with target.open("wb") as output:
        if hasattr(source, "getbuffer"):
            output.write(source.getbuffer())
        elif hasattr(source, "file"):
            shutil.copyfileobj(source.file, output)
        else:
            output.write(source.read())
    return target


def read_json(path: Path, default: Any | None = None) -> Any:
    """Read JSON with a helpful fallback for missing files."""

    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: Any) -> None:
    """Write indented JSON and create parent directories if needed."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def now_id(prefix: str) -> str:
    """Create a readable timestamp identifier."""

    return f"{prefix}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}"

