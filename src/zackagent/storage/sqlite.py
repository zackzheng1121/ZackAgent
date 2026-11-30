"""Local SQLite persistence for agent runs.

Data stays in a single local file. A new connection is opened per operation,
which keeps the store safe to use from FastAPI's worker threads.

File permissions (POSIX only): the database file is forced to 0600 and a data
directory created by this module is 0700, independent of the process umask.
A directory that already existed is left untouched. On Windows no explicit
ACLs are set; protection relies on the user profile directory's ACLs.
"""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from zackagent.agent.runtime import AgentRunResult

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id          TEXT PRIMARY KEY,
    created_at  TEXT NOT NULL,
    model       TEXT,
    user_input  TEXT NOT NULL,
    output      TEXT NOT NULL,
    stop_reason TEXT NOT NULL,
    steps       INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS run_events (
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    seq    INTEGER NOT NULL,
    type   TEXT NOT NULL,
    data   TEXT NOT NULL,
    PRIMARY KEY (run_id, seq)
);
"""


_POSIX = os.name == "posix"
_DIR_MODE = 0o700
_FILE_MODE = 0o600


def _prepare_private_file(path: Path) -> None:
    parent = path.parent
    if not parent.exists():
        parent.mkdir(parents=True, mode=_DIR_MODE, exist_ok=True)
        if _POSIX:
            os.chmod(parent, _DIR_MODE)  # mkdir's mode is reduced by umask
    if _POSIX:
        # Create the file ourselves so SQLite never creates it with umask
        # defaults (typically 0644). SQLite copies the main file's mode to its
        # journal/WAL files.
        fd = os.open(path, os.O_CREAT | os.O_RDWR, _FILE_MODE)
        os.close(fd)
        os.chmod(path, _FILE_MODE)  # also tighten a pre-existing file


class RunStore:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        _prepare_private_file(self.db_path)
        with closing(self._connect()) as conn, conn:
            conn.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def save_run(self, user_input: str, result: AgentRunResult, model: str | None = None) -> str:
        run_id = uuid.uuid4().hex
        created = datetime.now(timezone.utc).isoformat()
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "INSERT INTO runs (id, created_at, model, user_input, output, stop_reason, steps)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (run_id, created, model, user_input, result.output, result.stop_reason, result.steps),
            )
            conn.executemany(
                "INSERT INTO run_events (run_id, seq, type, data) VALUES (?, ?, ?, ?)",
                [
                    (run_id, i, e.type, json.dumps(e.data, ensure_ascii=False, default=str))
                    for i, e in enumerate(result.events)
                ],
            )
        return run_id

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
            if row is None:
                return None
            events = conn.execute(
                "SELECT type, data FROM run_events WHERE run_id = ? ORDER BY seq", (run_id,)
            ).fetchall()
        run = dict(row)
        run["events"] = [{"type": e["type"], "data": json.loads(e["data"])} for e in events]
        return run

    def list_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM runs ORDER BY created_at DESC, rowid DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_run(self, run_id: str) -> bool:
        with closing(self._connect()) as conn, conn:
            cur = conn.execute("DELETE FROM runs WHERE id = ?", (run_id,))
        return cur.rowcount > 0
