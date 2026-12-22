"""Independent, disposable checkpoints. Keys always include content and algorithm versions."""

import sqlite3
from contextlib import closing, contextmanager


@contextmanager
def cache(settings):
    with closing(sqlite3.connect(settings.data_dir / "cache.db")) as db:
        db.execute("CREATE TABLE IF NOT EXISTS cache(key TEXT PRIMARY KEY,value BLOB)")
        yield db
        db.commit()


def lookup(db, key):
    row = db.execute("SELECT value FROM cache WHERE key=?", (key,)).fetchone()
    return row[0] if row else None


def save(db, key, value):
    db.execute("INSERT OR REPLACE INTO cache VALUES (?,?)", (key, value))
    if db.total_changes % 16 == 0:
        db.commit()
