"""Durable, opt-in crossing totals for one configured camera."""

import csv
from datetime import UTC, datetime
import io
from pathlib import Path
import sqlite3
from zoneinfo import ZoneInfo


class ShiftTotals:
    def __init__(self, path: Path, timezone: ZoneInfo):
        self.path = path
        self.timezone = timezone
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS totals (
                shift_at TEXT NOT NULL, label TEXT NOT NULL, direction TEXT NOT NULL,
                count INTEGER NOT NULL CHECK(count > 0),
                PRIMARY KEY(shift_at, label, direction)
            )""")

    def connect(self):
        # Each call is used in a with-closing transaction; no shared connection.
        return _Connection(self.path)

    def shift_key(self, now):
        local = datetime.fromtimestamp(now, UTC).astimezone(self.timezone)
        return local.replace(hour=(local.hour // 8) * 8, minute=0, second=0,
                             microsecond=0, fold=0).isoformat()

    def crossing(self, now, label, direction):
        with self.connect() as db:
            db.execute("""INSERT INTO totals VALUES (?, ?, ?, 1)
                ON CONFLICT(shift_at, label, direction) DO UPDATE SET count=count+1""",
                       (self.shift_key(now), label, direction))

    def rows(self):
        with self.connect() as db:
            return db.execute("""SELECT shift_at, label, direction, count FROM totals
                ORDER BY shift_at DESC, label, direction LIMIT 5000""").fetchall()

    def csv(self):
        out = io.StringIO(newline="")
        writer = csv.writer(out)
        writer.writerow(("shift_start", "class", "direction", "count"))
        for shift, label, direction, count in self.rows():
            writer.writerow((shift, spreadsheet_literal(label), spreadsheet_literal(direction), count))
        return out.getvalue()


def spreadsheet_literal(value):
    if value.lstrip().startswith(("=", "+", "-", "@")) or value.startswith(("\t", "\r", "\n")):
        return "'" + value
    return value


class _Connection:
    def __init__(self, path):
        self.connection = sqlite3.connect(path, timeout=2)

    def __enter__(self):
        return self.connection.__enter__()

    def __exit__(self, exc_type, exc, traceback):
        try:
            return self.connection.__exit__(exc_type, exc, traceback)
        finally:
            self.connection.close()
