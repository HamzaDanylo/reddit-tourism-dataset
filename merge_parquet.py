from pathlib import Path
import duckdb

INPUT_DIR = Path(r"D:\naukma2nd\CSS\computational\fixing\parquet_parts")
OUTPUT_FILE = Path(r"D:\naukma2nd\CSS\computational\fixing\master_dataset.parquet")

pattern = str(INPUT_DIR / "*.parquet").replace("\\", "/")
out_str = str(OUTPUT_FILE).replace("\\", "/")

con = duckdb.connect()

# 1. Об'єднання, глобальна дедуплікація по (content_type, id) і сортування за часом
con.execute(f"""
    COPY (
        SELECT *
        FROM read_parquet('{pattern}', union_by_name=true)
        QUALIFY ROW_NUMBER() OVER (
            PARTITION BY content_type, id
            ORDER BY created_utc ASC
        ) = 1
        ORDER BY created_utc ASC
    )
    TO '{out_str}' (FORMAT PARQUET, COMPRESSION ZSTD);
""")

# 2. Швидка перевірка фінального датасету
print("=== SUMMARY ===")
total = con.execute(f"SELECT COUNT(*), MIN(created_date), MAX(created_date) FROM '{out_str}'").fetchone()
print(f"Total rows: {total[0]:,} | Period: {total[1]} .. {total[2]}")

print("\n=== BY YEAR-MONTH & TYPE ===")
rows = con.execute(f"""
    SELECT year_month, content_type, COUNT(*) AS cnt
    FROM '{out_str}'
    GROUP BY 1, 2
    ORDER BY 1, 2
""").fetchall()
for ym, ct, cnt in rows:
    print(f"{ym} | {ct:10} | {cnt:,}")

print("\n=== BY SUBREDDIT GROUP ===")
groups = con.execute(f"""
    SELECT subreddit_group, COUNT(*) AS cnt
    FROM '{out_str}'
    GROUP BY 1
    ORDER BY 2 DESC
""").fetchall()
for grp, cnt in groups:
    print(f"{grp:22} | {cnt:,}")