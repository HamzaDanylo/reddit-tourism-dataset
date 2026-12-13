import argparse
import json
import math
import sys
from pathlib import Path
from statistics import NormalDist

import duckdb
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

parser = argparse.ArgumentParser()
parser.add_argument("--parquet", default=str(config.MASTER_PARQUET))
parser.add_argument("--metrics", default=str(config.METRICS_FILE))
parser.add_argument("--monthly-csv", default=str(config.RESULTS_DIR / "h1_monthly.csv"))
args = parser.parse_args()

PERIODS = {}
for month in config.BASELINE_MONTHS:
    PERIODS[month] = "baseline"
for month in config.PRE_PREMIERE_MONTHS:
    PERIODS[month] = "pre"
for month in config.POST_PREMIERE_MONTHS:
    PERIODS[month] = "post"
MONTHS = list(PERIODS)

LEGACY_SUBREDDITS = tuple(
    dict.fromkeys(
        config.TOURISM_SUBREDDITS
        + tuple(sub for subs in config.LOCAL_SUBREDDITS.values() for sub in subs)
        + (config.DUBROVNIK_ACTIVITY_SUBREDDIT,)
    )
)
ALL_SUBREDDITS = LEGACY_SUBREDDITS

CASES = {
    "chernobyl": {"main": config.CHERNOBYL_PATTERN, "original": config.CHERNOBYL_PATTERN_ORIGINAL},
    "dubrovnik": {
        "main": config.DUBROVNIK_PATTERN,
        "show": config.DUBROVNIK_SHOW_PATTERN,
        "original": config.DUBROVNIK_PATTERN_ORIGINAL,
    },
}
FLAGS = [(case, name, pattern) for case, patterns in CASES.items() for name, pattern in patterns.items()]

CONTRASTS = [
    ("post_vs_baseline", "baseline", "post"),
    ("post_vs_pre", "pre", "post"),
    ("pre_vs_baseline", "baseline", "pre"),
]
Z = NormalDist().inv_cdf((1 + config.CONFIDENCE_LEVEL) / 2)


def placeholders(count):
    return ", ".join(["?"] * count)


def ratio_with_interval(x_ref, n_ref, x_target, n_target):
    if min(x_ref, x_target) == 0:
        return None
    ratio = (x_target / n_target) / (x_ref / n_ref)
    se = math.sqrt(1 / x_ref - 1 / n_ref + 1 / x_target - 1 / n_target)
    return ratio, ratio * math.exp(-Z * se), ratio * math.exp(Z * se)


parquet_sql = str(Path(args.parquet)).replace("'", "''")
con = duckdb.connect()
con.execute(f"CREATE VIEW reddit AS SELECT * FROM read_parquet('{parquet_sql}')")

total_rows = con.execute("SELECT COUNT(*) FROM reddit").fetchone()[0]
if total_rows != config.EXPECTED_ROWS:
    raise SystemExit(
        f"Wrong dataset: {total_rows:,} rows in {args.parquet}, expected {config.EXPECTED_ROWS:,}. "
        "Use the full master_dataset.parquet."
    )

flag_sql = ",\n  ".join(f"regexp_matches(t, ?) AS f_{case}_{name}" for case, name, _ in FLAGS)
create_base = f"""
CREATE TEMP TABLE base AS
SELECT subreddit, year_month, content_type, author,
  CASE WHEN content_type = 'submission' THEN 't3_' || id ELSE link_id END AS thread,
  (author IS NULL OR lower(author) IN ({placeholders(len(config.EXCLUDED_AUTHORS))}) OR regexp_matches(lower(author), ?)) AS excluded,
  {flag_sql}
FROM (
  SELECT subreddit, year_month, content_type, author, id, link_id,
    lower(COALESCE(title, '') || ' ' || COALESCE(text, '')) AS t
  FROM reddit
  WHERE subreddit IN ({placeholders(len(ALL_SUBREDDITS))}) AND year_month IN ({placeholders(len(MONTHS))})
)
"""
create_params = (
    list(config.EXCLUDED_AUTHORS)
    + [config.BOT_NAME_PATTERN]
    + [pattern for _, _, pattern in FLAGS]
    + list(ALL_SUBREDDITS)
    + MONTHS
)
con.execute(create_base, create_params)


def monthly(subreddits, flag, clean):
    condition = "AND NOT excluded" if clean else ""
    sql = f"""
SELECT year_month,
  COUNT(*) AS records,
  COUNT(DISTINCT author) AS active_authors,
  SUM({flag}::INT) AS mention_records,
  COUNT(DISTINCT CASE WHEN {flag} THEN author END) AS mention_authors,
  COUNT(DISTINCT CASE WHEN {flag} THEN thread END) AS mention_threads
FROM base
WHERE subreddit IN ({placeholders(len(subreddits))}) {condition}
GROUP BY year_month ORDER BY year_month
"""
    return con.execute(sql, list(subreddits)).df()


runs = []
for case, patterns in CASES.items():
    local = config.LOCAL_SUBREDDITS[case]
    for name in patterns:
        if name == "original":
            runs.append((case, "legacy", name, LEGACY_SUBREDDITS, False))
        else:
            runs.append((case, "tourism", name, config.TOURISM_SUBREDDITS, True))
            runs.append((case, "local", name, local, True))

frames = []
for case, population, name, subreddits, clean in runs:
    frame = monthly(subreddits, f"f_{case}_{name}", clean)
    frame.insert(0, "pattern", name)
    frame.insert(0, "population", population)
    frame.insert(0, "case", case)
    frame["period"] = frame.year_month.map(PERIODS)
    if case == "dubrovnik" and population != "legacy":
        frame.loc[frame.year_month.isin(config.PRE_PREMIERE_MONTHS) & ~frame.year_month.isin(config.DUBROVNIK_PRE_MONTHS), "period"] = "after_got_s8_start"
    frame["rate_records_per_10k"] = frame.mention_records / frame.records * config.PER_UNITS
    frame["rate_authors_per_10k"] = frame.mention_authors / frame.active_authors * config.PER_UNITS
    frame["rate_threads_per_10k_records"] = frame.mention_threads / frame.records * config.PER_UNITS
    frames.append(frame)

monthly_table = pd.concat(frames, ignore_index=True)
Path(args.monthly_csv).parent.mkdir(parents=True, exist_ok=True)
monthly_table.round(4).to_csv(args.monthly_csv, index=False)

contrast_rows = []
for (case, population, name), group in monthly_table.groupby(["case", "population", "pattern"]):
    sums = group.groupby("period")[["records", "active_authors", "mention_records", "mention_authors"]].sum()
    for basis, x_col, n_col in [
        ("records", "mention_records", "records"),
        ("authors", "mention_authors", "active_authors"),
    ]:
        for contrast, ref, target in CONTRASTS:
            if ref not in sums.index or target not in sums.index:
                continue
            result = ratio_with_interval(
                int(sums.loc[ref, x_col]),
                int(sums.loc[ref, n_col]),
                int(sums.loc[target, x_col]),
                int(sums.loc[target, n_col]),
            )
            if result is None:
                continue
            contrast_rows.append(
                {
                    "case": case,
                    "population": population,
                    "pattern": name,
                    "basis": basis,
                    "contrast": contrast,
                    "ratio": round(result[0], 3),
                    "ci_low": round(result[1], 3),
                    "ci_high": round(result[2], 3),
                    "ref_count": int(sums.loc[ref, x_col]),
                    "ref_exposure": int(sums.loc[ref, n_col]),
                    "target_count": int(sums.loc[target, x_col]),
                    "target_exposure": int(sums.loc[target, n_col]),
                }
            )

monthly_ratio_rows = []
for (case, population, name), group in monthly_table.groupby(["case", "population", "pattern"]):
    if name == "original":
        continue
    by_month = group.set_index("year_month")
    for basis, x_col, n_col in [
        ("records", "mention_records", "records"),
        ("authors", "mention_authors", "active_authors"),
    ]:
        baseline_rows = group[group.period == "baseline"]
        x_base = int(baseline_rows[x_col].sum())
        n_base = int(baseline_rows[n_col].sum())
        for month in by_month.index:
            if month in config.BASELINE_MONTHS:
                references = [("pooled_baseline_2018_excl_month", x_base - int(by_month.loc[month, x_col]), n_base - int(by_month.loc[month, n_col]))]
            else:
                references = [("pooled_baseline_2018", x_base, n_base)]
            same_month = "2018-" + month[5:]
            if month >= config.POST_PREMIERE_MONTHS[0] and same_month in by_month.index:
                references.append(("same_month_2018", int(by_month.loc[same_month, x_col]), int(by_month.loc[same_month, n_col])))
            for reference, x_ref, n_ref in references:
                result = ratio_with_interval(
                    x_ref, n_ref, int(by_month.loc[month, x_col]), int(by_month.loc[month, n_col])
                )
                if result is None:
                    result = (None, None, None)
                monthly_ratio_rows.append(
                    {
                        "case": case,
                        "population": population,
                        "pattern": name,
                        "basis": basis,
                        "year_month": month,
                        "reference": reference,
                        "ratio": None if result[0] is None else round(result[0], 3),
                        "ci_low": None if result[1] is None else round(result[1], 3),
                        "ci_high": None if result[2] is None else round(result[2], 3),
                        "ref_count": x_ref,
                        "target_count": int(by_month.loc[month, x_col]),
                    }
                )
pd.DataFrame(monthly_ratio_rows).to_csv(config.RESULTS_DIR / "h1_monthly_ratios.csv", index=False)

activity = con.execute(
    """
SELECT year_month, SUM((content_type = 'submission')::INT) AS posts, COUNT(*) AS records
FROM base WHERE subreddit = ? GROUP BY year_month ORDER BY year_month
""",
    [config.DUBROVNIK_ACTIVITY_SUBREDDIT],
).df()

metrics_path = Path(args.metrics)
metrics_path.parent.mkdir(parents=True, exist_ok=True)
metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
metrics["meta"] = {"rows": int(total_rows), "parquet": Path(args.parquet).name}
metrics["h1"] = {
    "contrasts": contrast_rows,
    "monthly_ratios": monthly_ratio_rows,
    "dubrovnik_subreddit_activity": {
        row.year_month: {"posts": int(row.posts), "records": int(row.records)} for row in activity.itertuples()
    },
    "notes": [
        "Author-based rates use author-months as units: one author active in a month counts once for that month.",
        "Intervals here use the log ratio normal approximation without overdispersion; dispersion-adjusted intervals and control destinations are in h1_robust (scripts/14_h1_robust.py).",
        "For Dubrovnik the pre period is March 2019 only; April 2019 follows the start of Game of Thrones season 8 on 2019-04-14 and is labelled after_got_s8_start.",
        "Monthly ratios for baseline months use the pooled 2018 baseline without the month itself; months with zero counts keep a row with empty ratio.",
        "Pattern 'original' on population 'legacy' reproduces the numbers of the first report.",
    ],
}
metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

pd.set_option("display.width", 220)
pd.set_option("display.max_rows", 200)
shown = pd.DataFrame(contrast_rows)
print(shown[shown.pattern != "original"].to_string(index=False))
print(f"\nSaved {args.monthly_csv} and {args.metrics}")
