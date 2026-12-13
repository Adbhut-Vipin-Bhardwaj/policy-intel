"""SQLite connection management, schema initialization, and migrations."""


from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
import sqlite3

SCHEMA_PATH = Path(__file__).with_name("schema.sql")
SCHEMA_VERSION = 1
# Maps target version -> migration function (e.g. {2: _migrate_v1_to_v2})
MIGRATIONS: dict[int, Callable[[sqlite3.Connection], None]] = {}


@contextmanager
def get_connection(db_path: Path) -> Iterator[sqlite3.Connection]:
    """
    Ensures db_path's parent dir exists, and provides a context manager
    that yields a SQLite connection ready for use.
    """
    conn = None
    try:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(db_path)
        # Read rows like a dict
        conn.row_factory = sqlite3.Row
        # Allow reads when something is writing to DB
        conn.execute("PRAGMA journal_mode=WAL")
        # Use foreign keys
        conn.execute("PRAGMA foreign_keys=ON")
        # Wait for 5 seconds if DB is locked
        conn.execute("PRAGMA busy_timeout=5000")
        with conn: # For committing transactions
            yield conn
    finally:
        if conn is not None:
            conn.close()


def _get_user_version(conn: sqlite3.Connection) -> int:
    """
    Returns the current user_version of the DB, defaulting to 0 if not set.
    """
    user_version = conn.execute("PRAGMA user_version").fetchone()[0]
    if user_version is None:
        return 0
    return int(user_version)


def _set_user_version(conn: sqlite3.Connection, version: int) -> None:
    """
    Set the user_version pragma.
    """
    conn.execute(f"PRAGMA user_version = {int(version)}")


def init_db(db_path: Path) -> None:
    """
    Initialise the database using SCHEMA_PATH and apply any pending migrations.
    """
    with get_connection(db_path) as conn:
        version = _get_user_version(conn)
        if version == 0:
            schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
            conn.executescript(schema_sql)
            _set_user_version(conn, SCHEMA_VERSION)
            return

        if version > SCHEMA_VERSION:
            raise RuntimeError(f"Database version {version} is newer than schema version {SCHEMA_VERSION} in code")

        for target in range(version + 1, SCHEMA_VERSION + 1):
            MIGRATIONS[target](conn)
            _set_user_version(conn, target)
