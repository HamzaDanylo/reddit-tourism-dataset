import argparse
import json
import sys
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

parser = argparse.ArgumentParser()
parser.add_argument("--parquet", default=str(config.MASTER_PARQUET))
args = parser.parse_args()

con = duckdb.connect()
con.execute("SET memory_limit='2GB'")
con.execute(f"SET temp_directory='{(config.TMP_DIR / 'duck').as_posix()}'")
pq = str(args.parquet).replace("'", "''")
con.execute(f"CREATE VIEW reddit AS SELECT * FROM read_parquet('{pq}')")

totals = con.execute(
    """
SELECT COUNT(*) AS records,
  COUNT(*) FILTER (WHERE content_type = 'submission') AS posts,
  COUNT(*) FILTER (WHERE content_type = 'comment') AS comments,
  COUNT(DISTINCT author) FILTER (WHERE author IS NOT NULL AND author <> '[deleted]') AS authors,
  COUNT(DISTINCT subreddit) AS subreddits,
  MIN(year_month) AS first_month,
  MAX(year_month) AS last_month,
  COUNT(DISTINCT year_month) AS months
FROM reddit
"""
).df().iloc[0]
if int(totals.records) != config.EXPECTED_ROWS:
    raise SystemExit("Wrong dataset")

by_sub = con.execute(
    """
SELECT subreddit_group, subreddit, COUNT(*) AS records,
  COUNT(*) FILTER (WHERE content_type = 'submission') AS posts,
  COUNT(DISTINCT author) FILTER (WHERE author IS NOT NULL AND author <> '[deleted]') AS authors
FROM reddit GROUP BY subreddit_group, subreddit ORDER BY records DESC
"""
).df()
by_sub["share_pct"] = (100 * by_sub.records / totals.records).round(2)
by_sub.to_csv(config.RESULTS_DIR / "dataset_subreddits.csv", index=False)
groups = by_sub.groupby("subreddit_group").records.sum().sort_values(ascending=False)

summary = {k: (v if isinstance(v, str) else int(v)) for k, v in totals.items()}
summary["group_share_pct"] = {g: round(100 * n / totals.records, 2) for g, n in groups.items()}
metrics = json.loads(config.METRICS_FILE.read_text(encoding="utf-8")) if config.METRICS_FILE.exists() else {}
metrics["dataset"] = summary
config.METRICS_FILE.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, indent=1))
print(by_sub.to_string(index=False))
