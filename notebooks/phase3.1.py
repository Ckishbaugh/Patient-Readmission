"""
feature_store.py
----------------
Loads diabetic_features.csv into a versioned SQLite feature store.

Usage:
    python feature_store.py --csv path/to/diabetic_features.csv

The store keeps a version history so you can always trace which data
version was used to train any given model in MLflow.
"""

import argparse
import hashlib
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd


DB_PATH = "feature_store.db"
TABLE_NAME = "features"
VERSION_TABLE = "feature_versions"


def get_file_hash(path: str) -> str:
    """MD5 hash of the CSV file — used as version fingerprint."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def init_db(conn: sqlite3.Connection):
    """Create version tracking table if it doesn't exist."""
    conn.execute(f"""
        CREATE TABLE IF NOT EXISTS {VERSION_TABLE} (
            version_id   INTEGER PRIMARY KEY AUTOINCREMENT,
            file_hash    TEXT NOT NULL,
            source_path  TEXT NOT NULL,
            num_rows     INTEGER NOT NULL,
            num_cols     INTEGER NOT NULL,
            loaded_at    TEXT NOT NULL
        )
    """)
    conn.commit()


def load_csv_to_store(csv_path: str) -> dict:
    """
    Load a CSV into the SQLite feature store.
    - Replaces the features table with the new data.
    - Appends a version record for audit tracking.

    Returns a dict with version metadata.
    """
    csv_path = str(Path(csv_path).resolve())
    file_hash = get_file_hash(csv_path)

    print(f"Loading: {csv_path}")
    df = pd.read_csv(csv_path)
    num_rows, num_cols = df.shape
    print(f"  Shape: {num_rows:,} rows x {num_cols} columns")
    print(f"  Target distribution:\n{df['readmitted'].value_counts().to_string()}")

    conn = sqlite3.connect(DB_PATH)
    init_db(conn)

    # Check if this exact file has already been loaded
    existing = pd.read_sql(
        f"SELECT * FROM {VERSION_TABLE} WHERE file_hash = ?",
        conn,
        params=(file_hash,),
    )
    if not existing.empty:
        version_id = int(existing.iloc[-1]["version_id"])
        print(f"\n  This file was already loaded (version_id={version_id}). Skipping.")
        conn.close()
        return {"version_id": version_id, "file_hash": file_hash, "status": "already_loaded"}

    # Write features table (replace)
    df.to_sql(TABLE_NAME, conn, if_exists="replace", index=False)
    print(f"  Written to table '{TABLE_NAME}' in {DB_PATH}")

    # Write version record
    loaded_at = datetime.utcnow().isoformat()
    cur = conn.execute(
        f"""INSERT INTO {VERSION_TABLE}
            (file_hash, source_path, num_rows, num_cols, loaded_at)
            VALUES (?, ?, ?, ?, ?)""",
        (file_hash, csv_path, num_rows, num_cols, loaded_at),
    )
    conn.commit()
    version_id = cur.lastrowid
    conn.close()

    print(f"\n  Feature store version_id={version_id} created at {loaded_at}")
    return {
        "version_id": version_id,
        "file_hash": file_hash,
        "num_rows": num_rows,
        "num_cols": num_cols,
        "loaded_at": loaded_at,
        "status": "loaded",
    }


def get_latest_version() -> dict | None:
    """Return metadata for the most recently loaded dataset version."""
    if not Path(DB_PATH).exists():
        return None
    conn = sqlite3.connect(DB_PATH)
    row = pd.read_sql(
        f"SELECT * FROM {VERSION_TABLE} ORDER BY version_id DESC LIMIT 1", conn
    )
    conn.close()
    return row.iloc[0].to_dict() if not row.empty else None


def fetch_features(version_id: int | None = None) -> tuple[pd.DataFrame, dict]:
    """
    Load features from the store.

    Args:
        version_id: If provided, verifies the store matches that version.
                    Pass None to just load whatever is current.

    Returns:
        (DataFrame, version_metadata)
    """
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql(f"SELECT * FROM {TABLE_NAME}", conn)

    version = pd.read_sql(
        f"SELECT * FROM {VERSION_TABLE} ORDER BY version_id DESC LIMIT 1", conn
    )
    conn.close()

    meta = version.iloc[0].to_dict()

    if version_id is not None and int(meta["version_id"]) != version_id:
        raise ValueError(
            f"Feature store version mismatch: "
            f"expected {version_id}, got {int(meta['version_id'])}"
        )

    return df, meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="Path to diabetic_features.csv")
    args = parser.parse_args()
    result = load_csv_to_store(args.csv)
    print("\nDone:", result)
