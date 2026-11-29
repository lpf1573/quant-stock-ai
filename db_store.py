"""
SQLite storage helpers for stockenv.

CSV files are still kept as exports, while output/stockenv.db becomes the
local structured store for app reads and scheduled jobs.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "output"
DB_PATH = OUTPUT_DIR / "stockenv.db"


CSV_TABLES = {
    "output/a_share_labeled_dataset_with_auto_manual_label.csv": {
        "table": "market_daily",
        "keys": ["date", "symbol"],
        "replace": True,
    },
    "output/latest_stock_signals.csv": {
        "table": "latest_stock_signals",
        "keys": ["date", "symbol"],
        "replace": True,
    },
    "output/yaogu_model_v3_signals.csv": {
        "table": "yaogu_v3_signals",
        "keys": ["date", "symbol"],
        "replace": True,
    },
    "output/yaogu_daily_top10.csv": {
        "table": "yaogu_daily_top10",
        "keys": ["date", "symbol"],
        "replace": True,
    },
    "output/global_risk_appetite.csv": {
        "table": "global_risk_appetite",
        "keys": ["date", "ticker"],
        "replace": True,
    },
    "output/us_overnight_signal.csv": {
        "table": "us_overnight_signal",
        "keys": ["date"],
        "replace": True,
    },
    "output/sector_rotation_daily.csv": {
        "table": "sector_rotation_daily",
        "keys": ["date", "sector"],
        "replace": True,
    },
    "output/sector_rotation_monthly.csv": {
        "table": "sector_rotation_monthly",
        "keys": ["month", "sector"],
        "replace": True,
    },
    "output/sector_rotation_latest.csv": {
        "table": "sector_rotation_latest",
        "keys": ["date", "sector"],
        "replace": True,
    },
}


def relative_path(path: str | Path) -> str:
    path = Path(path)
    if path.is_absolute():
        try:
            path = path.relative_to(ROOT)
        except ValueError:
            return str(path)
    return path.as_posix()


def table_for_path(path: str | Path) -> dict | None:
    return CSV_TABLES.get(relative_path(path))


def connect() -> sqlite3.Connection:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


def quote_ident(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def normalize_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "symbol" in out.columns:
        out["symbol"] = (
            out["symbol"]
            .astype(str)
            .str.replace("sh.", "", regex=False)
            .str.replace("sz.", "", regex=False)
            .str.replace(".SH", "", regex=False)
            .str.replace(".SZ", "", regex=False)
            .str.replace(".0", "", regex=False)
            .str.extract(r"(\d+)", expand=False)
            .fillna("")
            .str.zfill(6)
        )
    if "date" in out.columns:
        out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    return out


def prepare_for_sql(df: pd.DataFrame) -> pd.DataFrame:
    out = normalize_frame(df)
    out = out.where(pd.notna(out), None)
    for col in out.columns:
        out[col] = out[col].map(lambda value: None if value is None else str(value))
    return out


def table_exists(conn: sqlite3.Connection, table: str) -> bool:
    row = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
        (table,),
    ).fetchone()
    return row is not None


def existing_columns(conn: sqlite3.Connection, table: str) -> list[str]:
    if not table_exists(conn, table):
        return []
    rows = conn.execute(f"PRAGMA table_info({quote_ident(table)})").fetchall()
    return [row[1] for row in rows]


def ensure_table(conn: sqlite3.Connection, table: str, columns: list[str]) -> None:
    if not columns:
        return
    if not table_exists(conn, table):
        cols_sql = ", ".join(f"{quote_ident(col)} TEXT" for col in columns)
        conn.execute(f"CREATE TABLE {quote_ident(table)} ({cols_sql})")
        return

    known = set(existing_columns(conn, table))
    for col in columns:
        if col not in known:
            conn.execute(f"ALTER TABLE {quote_ident(table)} ADD COLUMN {quote_ident(col)} TEXT")


def create_indexes(conn: sqlite3.Connection, table: str, keys: list[str]) -> None:
    if not keys:
        return
    known = set(existing_columns(conn, table))
    index_cols = [col for col in keys if col in known]
    if not index_cols:
        return
    name = f"idx_{table}_{'_'.join(index_cols)}"
    cols_sql = ", ".join(quote_ident(col) for col in index_cols)
    conn.execute(f"CREATE INDEX IF NOT EXISTS {quote_ident(name)} ON {quote_ident(table)} ({cols_sql})")


def delete_existing_keys(conn: sqlite3.Connection, table: str, df: pd.DataFrame, keys: list[str]) -> None:
    keys = [key for key in keys if key in df.columns]
    if not keys:
        return
    key_df = df[keys].dropna().drop_duplicates()
    if key_df.empty:
        return
    where_sql = " AND ".join(f"{quote_ident(key)} = ?" for key in keys)
    sql = f"DELETE FROM {quote_ident(table)} WHERE {where_sql}"
    conn.executemany(sql, [tuple(row) for row in key_df.itertuples(index=False, name=None)])


def sync_dataframe(
    df: pd.DataFrame,
    table: str,
    key_cols: list[str] | None = None,
    replace: bool = False,
) -> None:
    if df is None or df.empty:
        return
    out = prepare_for_sql(df)
    key_cols = key_cols or []
    with connect() as conn:
        if replace and table_exists(conn, table):
            conn.execute(f"DROP TABLE {quote_ident(table)}")
        ensure_table(conn, table, list(out.columns))
        if not replace:
            delete_existing_keys(conn, table, out, key_cols)
        out.to_sql(table, conn, if_exists="append", index=False)
        create_indexes(conn, table, key_cols)


def read_csv_file(path: str | Path) -> pd.DataFrame | None:
    path = Path(path)
    if not path.exists():
        return None
    for enc in ["utf-8-sig", "utf-8", "gbk"]:
        try:
            return pd.read_csv(path, encoding=enc, dtype=str)
        except Exception:
            pass
    try:
        return pd.read_csv(path, dtype=str)
    except Exception:
        return None


def sync_csv(path: str | Path, table: str | None = None, key_cols: list[str] | None = None, replace: bool | None = None) -> bool:
    config = table_for_path(path) or {}
    table = table or config.get("table")
    key_cols = key_cols if key_cols is not None else config.get("keys", [])
    replace = bool(config.get("replace", False) if replace is None else replace)
    if not table:
        return False
    df = read_csv_file(path)
    if df is None or df.empty:
        return False
    sync_dataframe(df, table=table, key_cols=key_cols, replace=replace)
    return True


def sync_known_outputs(paths: list[str | Path] | None = None) -> None:
    for path in paths or CSV_TABLES.keys():
        sync_csv(ROOT / path)


def read_table(table: str) -> pd.DataFrame | None:
    if not DB_PATH.exists():
        return None
    with connect() as conn:
        if not table_exists(conn, table):
            return None
        try:
            df = pd.read_sql_query(f"SELECT * FROM {quote_ident(table)}", conn, dtype=str)
        except Exception:
            return None
    return df if not df.empty else None


def read_path(path: str | Path) -> pd.DataFrame | None:
    config = table_for_path(path)
    if not config:
        return None
    return read_table(config["table"])


def read_csv_or_db(path: str | Path) -> pd.DataFrame | None:
    from_db = read_path(path)
    if from_db is not None and not from_db.empty:
        return from_db
    return read_csv_file(path)
