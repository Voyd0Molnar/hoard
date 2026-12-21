# Copyright (c) 2026 re-v0
# SPDX-License-Identifier: MPL-2.0
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The database: opening it, and the vectors stored in it."""

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import paths

VECTOR_DTYPE = np.dtype("<f4")
# The two kinds of vectors: what the tags say (always), and what CLIP sees
# (the add-on, when installed).
TAG_MODEL = "tags-v1"
CLIP_MODEL = "clip-vit-b32"


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def connect(path: Path | None = None) -> sqlite3.Connection:
    path = Path(path) if path else paths.database_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    # The window reads and writes the same file: wait for it rather than
    # fail, and let it read while this writes (WAL).
    db = sqlite3.connect(path, timeout=30)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode = WAL")
    db.executescript(paths.SCHEMA.read_text(encoding="utf-8"))
    migrate(db)
    return db


def migrate(db: sqlite3.Connection) -> None:
    """Columns added after the first schema; CREATE TABLE IF NOT EXISTS
    leaves an older table as it was."""
    columns = {row[1] for row in db.execute("PRAGMA table_info(images)")}
    if "file_url" not in columns:
        db.execute("ALTER TABLE images ADD COLUMN file_url TEXT")
    if "meta" not in columns:
        db.execute("ALTER TABLE images ADD COLUMN meta TEXT NOT NULL DEFAULT '{}'")
    if "guessed_tags" not in columns:
        db.execute("ALTER TABLE images ADD COLUMN guessed_tags TEXT NOT NULL DEFAULT ''")
    if "duplicate_of" not in columns:
        db.execute("ALTER TABLE images ADD COLUMN duplicate_of INTEGER")
    if "auc" not in {row[1] for row in db.execute("PRAGMA table_info(taste)")}:
        db.execute("ALTER TABLE taste ADD COLUMN auc REAL")
    if "times" not in {row[1] for row in db.execute("PRAGMA table_info(shown)")}:
        db.execute("ALTER TABLE shown ADD COLUMN times INTEGER NOT NULL DEFAULT 1")
    db.commit()


def to_blob(vector: np.ndarray) -> bytes:
    return np.ascontiguousarray(vector, dtype=VECTOR_DTYPE).tobytes()


def from_blob(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=VECTOR_DTYPE)


def normalized(matrix: np.ndarray) -> np.ndarray:
    """Rows scaled to length 1; a zero row stays zero."""
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


def add_image(db: sqlite3.Connection, *, kind: str, source: str, post_id: str | None = None,
              local_path: str | None = None, thumb_path: str | None = None,
              post_url: str | None = None, width: int = 0, height: int = 0,
              tags: str = "", rating: str = "", file_url: str | None = None,
              meta: str = "{}") -> int | None:
    """Adds an image unless it is already known (same file, or same post of
    the same site). Returns the new row id, or None when it was known."""
    cursor = db.execute(
        "INSERT OR IGNORE INTO images (kind, source, post_id, local_path, thumb_path, post_url,"
        " width, height, tags, rating, added_at, file_url, meta) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (kind, source, post_id, local_path, thumb_path, post_url, width, height, tags, rating, now(),
         file_url, meta))
    return cursor.lastrowid if cursor.rowcount else None


def vectors(db: sqlite3.Connection, model: str, where: str = "1", args: tuple = ()) -> tuple[list[int], np.ndarray]:
    """Ids and vectors of the embedded images matching `where` (on images)."""
    rows = db.execute(
        f"SELECT images.id, embeddings.vector FROM images JOIN embeddings ON embeddings.image_id = images.id"
        f" WHERE embeddings.model = ? AND ({where}) ORDER BY images.id", (model, *args)).fetchall()
    if not rows:
        return [], np.zeros((0, 0), dtype=np.float32)
    return [r[0] for r in rows], np.stack([from_blob(r[1]) for r in rows])


def has_vectors(db: sqlite3.Connection, model: str) -> bool:
    return db.execute("SELECT 1 FROM embeddings WHERE model = ? LIMIT 1", (model,)).fetchone() is not None
