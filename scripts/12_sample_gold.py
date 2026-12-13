import argparse
import sys
from pathlib import Path

import duckdb
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

parser = argparse.ArgumentParser()
parser.add_argument("--parquet", default=str(config.MASTER_PARQUET))
parser.add_argument("--per-cell", type=int, default=25)
parser.add_argument("--per-cell-chernobyl", type=int, default=40)
parser.add_argument("--title-chars", type=int, default=300)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--max-chars", type=int, default=1200)
parser.add_argument("--out-dir", default=str(config.REPO_ROOT / "labeling"))
parser.add_argument("--force", action="store_true")
args = parser.parse_args()

out_dir = Path(args.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)
existing = [p for p in (out_dir / "h3_gold_rater_a.csv", out_dir / "h3_gold_rater_b.csv", out_dir / "h3_gold_key.csv") if p.exists()]
if existing and not args.force:
    raise SystemExit(f"Labeling files already exist ({', '.join(p.name for p in existing)}); they may contain manual labels. Use --out-dir for a new folder or --force to overwrite.")

parquet_sql = str(Path(args.parquet)).replace("'", "''")
con = duckdb.connect()
con.execute(f"CREATE VIEW reddit AS SELECT * FROM read_parquet('{parquet_sql}')")

cases = {
    "chernobyl": config.CHERNOBYL_PATTERN,
    "dubrovnik": config.DUBROVNIK_PATTERN,
}
periods = {
    "baseline": config.BASELINE_MONTHS,
    "post": config.POST_PREMIERE_MONTHS,
}


def placeholders(count):
    return ", ".join(["?"] * count)


frames = []
for case, pattern in cases.items():
    for period, months in periods.items():
        limit = args.per_cell_chernobyl if case == "chernobyl" else args.per_cell
        sql = f"""
WITH cand AS (
  SELECT id, content_type, subreddit, year_month, link_id, title,
    LEFT(TRIM(COALESCE(title, '') || ' ' || COALESCE(text, '')), {args.max_chars}) AS full_text
  FROM reddit
  WHERE subreddit IN ({placeholders(len(config.TOURISM_SUBREDDITS))})
    AND year_month IN ({placeholders(len(months))})
    AND author IS NOT NULL
    AND lower(author) NOT IN ({placeholders(len(config.EXCLUDED_AUTHORS))})
    AND NOT regexp_matches(lower(author), ?)
    AND regexp_matches(lower(COALESCE(title, '') || ' ' || COALESCE(text, '')), ?)
),
picked AS (
  SELECT * FROM cand ORDER BY hash(id || '{args.seed}') LIMIT {limit}
)
SELECT p.id, p.content_type, p.subreddit, p.year_month, p.link_id, p.full_text,
  LEFT(COALESCE(CASE WHEN p.content_type = 'submission' THEN p.title ELSE t.title END, ''), {args.title_chars}) AS thread_title
FROM picked p
LEFT JOIN (SELECT id, title FROM reddit WHERE content_type = 'submission') t
  ON p.content_type <> 'submission' AND t.id = substr(p.link_id, 4)
"""
        params = (
            list(config.TOURISM_SUBREDDITS)
            + list(months)
            + list(config.EXCLUDED_AUTHORS)
            + [config.BOT_NAME_PATTERN, pattern]
        )
        frame = con.execute(sql, params).df()
        frame["case"] = case
        frame["period"] = period
        frames.append(frame)

sample = pd.concat(frames, ignore_index=True).sample(frac=1, random_state=args.seed).reset_index(drop=True)
sample.insert(0, "sample_id", range(1, len(sample) + 1))


def build_url(row):
    if row.content_type == "submission":
        return f"https://www.reddit.com/comments/{row.id}/"
    return f"https://www.reddit.com/comments/{str(row.link_id)[3:]}/_/{row.id}/"


sample["url"] = sample.apply(build_url, axis=1)
sample["full_text"] = sample.full_text.str.replace(r"\s+", " ", regex=True).str.strip()

sheet = sample[["sample_id", "case", "subreddit", "content_type", "thread_title", "full_text", "url"]].copy()
sheet["is_place_mention"] = ""
sheet["intent"] = ""
sheet["note"] = ""

for rater in ("a", "b"):
    sheet.to_csv(out_dir / f"h3_gold_rater_{rater}.csv", index=False)

sample[["sample_id", "case", "period", "year_month", "id"]].to_csv(out_dir / "h3_gold_key.csv", index=False)

print(f"Saved {len(sample)} mentions to {out_dir}")
print(sample.groupby(["case", "period"]).size().to_string())
