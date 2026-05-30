from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pandas as pd
import psycopg


ROOT = Path(__file__).resolve().parents[2]
RAW_ROOT = ROOT / "data" / "raw" / "amazon_reviews_2023"
SQL_ROOT = ROOT / "warehouse" / "sql"
MART_ROOT = ROOT / "warehouse" / "marts"


def get_conninfo() -> str:
    host = os.getenv("POSTGRES_HOST", "127.0.0.1")
    port = os.getenv("POSTGRES_PORT", "15432")
    db = os.getenv("POSTGRES_DB", "semantic_demo")
    user = os.getenv("POSTGRES_USER", "postgres")
    password = os.getenv("POSTGRES_PASSWORD", "postgres")
    return f"host={host} port={port} dbname={db} user={user} password={password}"


def execute_sql_file(conn: psycopg.Connection, path: Path) -> None:
    sql = path.read_text(encoding="utf-8")
    with conn.cursor() as cur:
        cur.execute(sql)
    conn.commit()


def copy_dataframe(conn: psycopg.Connection, df: pd.DataFrame, table_name: str) -> None:
    columns = list(df.columns)
    copy_sql = (
        f"COPY {table_name} ({', '.join(columns)}) "
        "FROM STDIN WITH (FORMAT CSV, HEADER FALSE, NULL '\\N')"
    )
    with tempfile.NamedTemporaryFile("w+", suffix=".csv", encoding="utf-8", newline="", delete=False) as tmp:
        tmp_path = Path(tmp.name)
        df.to_csv(tmp, index=False, header=False, na_rep="\\N")
    try:
        with conn.cursor() as cur, tmp_path.open("r", encoding="utf-8") as handle:
            with cur.copy(copy_sql) as copy:
                while chunk := handle.read(1024 * 1024):
                    copy.write(chunk)
        conn.commit()
    finally:
        tmp_path.unlink(missing_ok=True)


def load_reviews(conn: psycopg.Connection) -> None:
    df = pd.read_parquet(RAW_ROOT / "all_beauty_reviews.parquet")
    df = df.fillna(
        {
            "title": "",
            "text": "",
            "images_json": "",
            "asin": "",
            "parent_asin": "",
            "user_id": "",
            "review_ts": "",
            "review_date": "",
            "helpful_vote": 0,
        }
    )
    copy_dataframe(conn, df, "staging.raw_review_all_beauty")


def load_meta(conn: psycopg.Connection) -> None:
    df = pd.read_parquet(RAW_ROOT / "all_beauty_meta.parquet")
    df = df.fillna(
        {
            "main_category": "",
            "title": "",
            "average_rating": 0,
            "rating_number": 0,
            "features_json": "",
            "description_json": "",
            "price": "",
            "images_json": "",
            "videos_json": "",
            "store": "",
            "categories_json": "",
            "details_json": "",
            "parent_asin": "",
            "bought_together_json": "",
            "subtitle": "",
            "author": "",
        }
    )
    copy_dataframe(conn, df, "staging.raw_meta_all_beauty")


def rebuild_marts(conn: psycopg.Connection) -> None:
    with conn.cursor() as cur:
        cur.execute("DROP TABLE IF EXISTS mart.fact_review_insights")
        cur.execute("DROP TABLE IF EXISTS mart.fact_opportunity_scores")
        cur.execute("DROP TABLE IF EXISTS mart.fact_model_scores")
    conn.commit()
    for path in [
        MART_ROOT / "dim_products.sql",
        MART_ROOT / "fact_reviews.sql",
        MART_ROOT / "fact_product_daily_metrics.sql",
        MART_ROOT / "fact_review_insights.sql",
        MART_ROOT / "fact_opportunity_scores.sql",
        MART_ROOT / "fact_model_scores.sql",
    ]:
        execute_sql_file(conn, path)


def main() -> None:
    conninfo = get_conninfo()
    with psycopg.connect(conninfo, autocommit=False) as conn:
        execute_sql_file(conn, SQL_ROOT / "init_postgres.sql")
        with conn.cursor() as cur:
            cur.execute("TRUNCATE staging.raw_review_all_beauty")
            cur.execute("TRUNCATE staging.raw_meta_all_beauty")
        conn.commit()
        load_reviews(conn)
        load_meta(conn)
        rebuild_marts(conn)
    print("loaded parquet into Postgres and rebuilt marts")


if __name__ == "__main__":
    main()
