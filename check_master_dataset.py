from pathlib import Path
import duckdb


con = duckdb.connect()
con.execute("CREATE VIEW d AS SELECT * FROM read_parquet('D:/naukma2nd/CSS/computational/fixing/master_dataset.parquet')")

cur = con.execute("""
    SELECT * FROM (
        PIVOT d ON year_month USING COUNT(*) GROUP BY subreddit_group, subreddit
    ) ORDER BY subreddit_group, subreddit
""")
print(" | ".join(c[0] for c in cur.description))
for row in cur.fetchall():
    print(" | ".join("-" if v is None else str(v) for v in row))

DATASET = Path(r"D:\naukma2nd\CSS\computational\fixing\master_dataset.parquet")
SPIKE_MONTHS = ("2019-04", "2019-05", "2019-06")
SPIKE_MONTH = "2019-05"
TOP_N = 20

path = str(DATASET).replace("\\", "/")
con = duckdb.connect()
con.execute(f"CREATE VIEW d AS SELECT * FROM read_parquet('{path}')")
schema = {row[0]: row[1] for row in con.execute("DESCRIBE d").fetchall()}


def has(*cols):
    return all(c in schema for c in cols)


def fmt(value):
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:,.2f}"
    return str(value)


def show(title, sql):
    print(f"\n=== {title} ===")
    rows = con.execute(sql).fetchall()
    if not rows:
        print("(порожньо)")
    for row in rows:
        print(" | ".join(fmt(v) for v in row))


def skip(title, missing):
    print(f"\n=== {title} ===")
    print(f"Пропущено, немає колонок: {', '.join(missing)}")


print("=== SCHEMA ===")
for name, dtype in schema.items():
    print(f"{name:25} | {dtype}")

show("TOTAL", "SELECT COUNT(*) AS total_rows FROM d")

if has("content_type", "id"):
    show(
        "DUPLICATES (очікується 0)",
        "SELECT COUNT(*) - COUNT(DISTINCT (content_type, id)) AS duplicate_rows FROM d",
    )
else:
    skip("DUPLICATES", [c for c in ("content_type", "id") if c not in schema])

null_exprs = ",\n    ".join(
    f"COUNT(*) FILTER (WHERE {c} IS NULL) AS null_{c}" for c in schema
)
show("NULLS PER COLUMN", f"SELECT\n    {null_exprs}\nFROM d")

if has("author"):
    show(
        "MISSING AUTHORS",
        """
        SELECT
            COUNT(*) FILTER (WHERE author IS NULL) AS null_author,
            COUNT(*) FILTER (WHERE author = '[deleted]') AS deleted_author,
            ROUND(100.0 * COUNT(*) FILTER (WHERE author IS NULL OR author = '[deleted]') / COUNT(*), 2) AS pct_missing
        FROM d
        """,
    )

if has("body", "content_type"):
    show(
        "REMOVED OR EMPTY COMMENT BODIES",
        """
        SELECT
            COUNT(*) FILTER (WHERE body IS NULL OR TRIM(body) = '') AS empty_body,
            COUNT(*) FILTER (WHERE body IN ('[removed]', '[deleted]')) AS removed_body,
            ROUND(100.0 * COUNT(*) FILTER (WHERE body IN ('[removed]', '[deleted]')) / COUNT(*), 2) AS pct_removed
        FROM d
        WHERE content_type = 'comment'
        """,
    )

if has("created_utc", "created_date"):
    dtype = schema["created_utc"].upper()
    numeric = any(t in dtype for t in ("INT", "DOUBLE", "FLOAT", "DECIMAL", "REAL"))
    if numeric:
        ts_expr = "CAST(epoch_ms(CAST(created_utc AS BIGINT) * 1000) AS DATE)"
    else:
        ts_expr = "CAST(created_utc AS DATE)"
    show(
        "DATE CONSISTENCY (очікується 0 розбіжностей)",
        f"""
        SELECT COUNT(*) AS mismatched_rows
        FROM d
        WHERE {ts_expr} <> CAST(created_date AS DATE)
        """,
    )
else:
    skip("DATE CONSISTENCY", [c for c in ("created_utc", "created_date") if c not in schema])

if has("created_date", "year_month"):
    show(
        "YEAR_MONTH CONSISTENCY (очікується 0 розбіжностей)",
        """
        SELECT COUNT(*) AS mismatched_rows
        FROM d
        WHERE strftime(CAST(created_date AS DATE), '%Y-%m') <> year_month
        """,
    )

if has("year_month", "content_type"):
    show(
        "BY YEAR-MONTH AND TYPE",
        """
        SELECT year_month, content_type, COUNT(*) AS cnt
        FROM d
        GROUP BY 1, 2
        ORDER BY 1, 2
        """,
    )

if has("year_month", "subreddit_group", "content_type"):
    show(
        "COMMENTS BY SUBREDDIT GROUP AND MONTH",
        """
        SELECT subreddit_group, year_month, COUNT(*) AS cnt
        FROM d
        WHERE content_type = 'comment'
        GROUP BY 1, 2
        ORDER BY 1, 2
        """,
    )

if has("created_date", "year_month"):
    months = ", ".join(f"'{m}'" for m in SPIKE_MONTHS)
    show(
        f"DAILY COUNTS FOR {', '.join(SPIKE_MONTHS)}",
        f"""
        SELECT created_date, COUNT(*) AS cnt
        FROM d
        WHERE year_month IN ({months})
        GROUP BY 1
        ORDER BY 1
        """,
    )

if has("author", "year_month"):
    show(
        f"TOP {TOP_N} AUTHORS IN {SPIKE_MONTH}",
        f"""
        SELECT
            author,
            COUNT(*) AS cnt,
            ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 3) AS pct_of_month
        FROM d
        WHERE year_month = '{SPIKE_MONTH}'
        GROUP BY 1
        ORDER BY 2 DESC
        LIMIT {TOP_N}
        """,
    )
    show(
        "AUTHOR CONCENTRATION PER MONTH (частка топ-10 авторів, без [deleted])",
        """
        WITH per_author AS (
            SELECT year_month, author, COUNT(*) AS cnt
            FROM d
            WHERE author IS NOT NULL AND author <> '[deleted]'
            GROUP BY 1, 2
        ),
        ranked AS (
            SELECT year_month, cnt,
                   ROW_NUMBER() OVER (PARTITION BY year_month ORDER BY cnt DESC) AS rn,
                   SUM(cnt) OVER (PARTITION BY year_month) AS month_total
            FROM per_author
        )
        SELECT year_month,
               ROUND(100.0 * SUM(cnt) FILTER (WHERE rn <= 10) / MAX(month_total), 2) AS top10_pct
        FROM ranked
        GROUP BY 1
        ORDER BY 1
        """,
    )

if has("subreddit", "year_month"):
    show(
        "UNIQUE SUBREDDITS AND ROWS PER SUBREDDIT BY MONTH",
        """
        SELECT
            year_month,
            COUNT(DISTINCT subreddit) AS subreddits,
            ROUND(COUNT(*) * 1.0 / COUNT(DISTINCT subreddit), 1) AS rows_per_subreddit
        FROM d
        GROUP BY 1
        ORDER BY 1
        """,
    )
    show(
        "SUBREDDITS PRESENT IN SOME MONTHS BUT NOT IN ALL",
        """
        WITH m AS (
            SELECT subreddit, COUNT(DISTINCT year_month) AS months_present
            FROM d
            GROUP BY 1
        )
        SELECT months_present, COUNT(*) AS subreddits
        FROM m
        GROUP BY 1
        ORDER BY 1
        """,
    )
elif has("year_month"):
    skip("SUBREDDIT COVERAGE", ["subreddit"])

print(con.execute("""
    SELECT
        content_type,
        COUNT(*) FILTER (WHERE title = '') AS empty_title,
        COUNT(*) FILTER (WHERE text = '') AS empty_text,
        COUNT(*) FILTER (WHERE parent_id = '') AS empty_parent,
        COUNT(*) FILTER (WHERE text IN ('[removed]', '[deleted]')) AS removed_text
    FROM d
    GROUP BY 1
""").fetchall())

print(con.execute("""
    SELECT COUNT(*) FROM d WHERE author ILIKE '%automoderator%' OR author ILIKE '%bot'
""").fetchone())

for ct in ("comment", "submission"):
    print(f"\n=== {ct.upper()} ===")
    cur = con.execute(f"""
        PIVOT (SELECT * FROM d WHERE content_type = '{ct}')
        ON year_month USING COUNT(*) GROUP BY subreddit
        ORDER BY subreddit
    """)
    print(" | ".join(c[0] for c in cur.description))
    for row in cur.fetchall():
        print(" | ".join(str(v) for v in row))

print(con.execute("""
    SELECT author, COUNT(*) AS cnt
    FROM d
    WHERE author ILIKE '%automoderator%' OR author ILIKE '%bot'
    GROUP BY 1
    ORDER BY 2 DESC
    LIMIT 20
""").fetchall())