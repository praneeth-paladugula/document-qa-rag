from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

from document_qa.config import load_config


def format_value(value):
    if value is None:
        return "NULL"
    if isinstance(value, bytes):
        return f"<bytes:{len(value)}>"
    if isinstance(value, str):
        compact = " ".join(value.split())
        return compact if len(compact) <= 160 else f"{compact[:157]}..."
    return str(value)


def table_names(connection: sqlite3.Connection) -> list[str]:
    rows = connection.execute(
        """
        SELECT name
        FROM sqlite_master
        WHERE type = 'table' AND name NOT LIKE 'sqlite_%'
        ORDER BY name
        """
    ).fetchall()
    return [row[0] for row in rows]


def row_count(connection: sqlite3.Connection, table: str) -> int:
    query = f'SELECT COUNT(*) FROM "{table}"'
    return int(connection.execute(query).fetchone()[0])


def sample_rows(connection: sqlite3.Connection, table: str, limit: int):
    query = f'SELECT * FROM "{table}" LIMIT ?'
    cursor = connection.execute(query, (limit,))
    columns = [description[0] for description in cursor.description]
    rows = cursor.fetchall()
    return columns, rows


def print_table(connection: sqlite3.Connection, table: str, limit: int) -> None:
    print(f"\n=== {table} ===")
    print(f"row_count: {row_count(connection, table)}")

    columns, rows = sample_rows(connection, table, limit)
    if not rows:
        print("sample_rows: <empty>")
        return

    print("columns:")
    for column in columns:
        print(f"- {column}")

    print("sample_rows:")
    for row in rows:
        record = {column: format_value(value) for column, value in zip(columns, row)}
        print(json.dumps(record, ensure_ascii=True, indent=2))


def resolve_db_path(path_arg: str | None) -> Path:
    if path_arg:
        return Path(path_arg)
    config = load_config()
    return config.chroma_persist_dir / "chroma.sqlite3"


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect a local Chroma SQLite database")
    parser.add_argument(
        "--db-path",
        help="Path to chroma.sqlite3. Defaults to CHROMA_PERSIST_DIR/chroma.sqlite3.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Number of sample rows to print per table",
    )
    args = parser.parse_args()

    db_path = resolve_db_path(args.db_path)
    if not db_path.exists():
        raise FileNotFoundError(f"Chroma database not found: {db_path}")

    print(f"database: {db_path}")
    with sqlite3.connect(db_path) as connection:
        tables = table_names(connection)
        if not tables:
            print("No tables found.")
            return

        print("tables:")
        for table in tables:
            print(f"- {table}")

        for table in tables:
            print_table(connection, table, args.limit)


if __name__ == "__main__":
    main()
