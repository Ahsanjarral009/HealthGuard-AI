"""Create a consistent online SQLite backup without copying live WAL files."""
import argparse
from contextlib import closing
import os
from pathlib import Path
import sqlite3


def backup_database(destination):
    source = Path(os.environ.get("HEALTHGUARD_DB_PATH", Path(__file__).parent / "data" / "healthguard.sqlite3")).resolve()
    destination = Path(destination).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Database does not exist: {source}")
    if destination == source:
        raise ValueError("Backup destination must differ from the live database")
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Reserve a new file; do not overwrite an existing backup.
    descriptor = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.close(descriptor)
    try:
        with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True, timeout=15)) as src:
            with closing(sqlite3.connect(destination)) as dst:
                src.backup(dst, pages=256, sleep=0.1)
                result = dst.execute("PRAGMA quick_check").fetchone()[0]
                if result != "ok":
                    raise RuntimeError(f"Backup integrity check failed: {result}")
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", help="New output .sqlite3 path (must not exist)")
    args = parser.parse_args()
    print(backup_database(args.destination))
