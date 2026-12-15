import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

parser = argparse.ArgumentParser()
parser.add_argument("--parquet", default=str(config.MASTER_PARQUET))
parser.add_argument("--db", default=str(config.TMP_DIR / "h2_work.duckdb"))
parser.add_argument("--stage", choices=["build", "legacy", "analyze", "all"], default="all")
args = parser.parse_args()

Z = stats.norm.ppf((1 + config.CONFIDENCE_LEVEL) / 2)
DAY = 86400
END_TS = int(datetime.fromisoformat(config.DATA_END_DATE).replace(tzinfo=timezone.utc).timestamp()) + DAY - 1
FANDOM_ALL = sorted({s for c in ("chernobyl_all", "got", "sopranos") for s in config.H2_COHORTS[c]["subreddits"]})
CONTROL_SUBS = list(config.H2_COHORTS["control_may"]["subreddits"])
SOURCE_SUBS = sorted(set(FANDOM_ALL) | set(CONTROL_SUBS))


def ts_of(day):
    return int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp())


def placeholders(count):
    return ", ".join(["?"] * count)


def connect():
    con = duckdb.connect(args.db)
    con.execute("SET memory_limit='2GB'")
    con.execute(f"SET temp_directory='{(config.TMP_DIR / 'duck').as_posix()}'")
    con.execute("SET threads=4")
    parquet_sql = str(Path(args.parquet)).replace("'", "''")
    con.execute(f"CREATE OR REPLACE VIEW reddit AS SELECT * FROM read_parquet('{parquet_sql}')")
    return con


def build(con):
    total = con.execute("SELECT COUNT(*) FROM reddit").fetchone()[0]
    if total != config.EXPECTED_ROWS:
        raise SystemExit(f"Wrong dataset: {total:,} rows, expected {config.EXPECTED_ROWS:,}.")
    clean = f"""author IS NOT NULL AND lower(author) NOT IN ({placeholders(len(config.EXCLUDED_AUTHORS))}) AND NOT regexp_matches(lower(author), ?)"""
    clean_params = list(config.EXCLUDED_AUTHORS) + [config.BOT_NAME_PATTERN]
    con.execute(
        f"CREATE OR REPLACE TABLE src AS SELECT author, subreddit, created_utc AS ts FROM reddit WHERE subreddit IN ({placeholders(len(SOURCE_SUBS))}) AND {clean}",
        SOURCE_SUBS + clean_params,
    )
    con.execute(
        f"""CREATE OR REPLACE TABLE tour AS
SELECT author, created_utc AS ts,
  regexp_matches(lower(COALESCE(title, '') || ' ' || COALESCE(text, '')), ?) AS place_chernobyl,
  regexp_matches(lower(COALESCE(title, '') || ' ' || COALESCE(text, '')), ?) AS place_dubrovnik
FROM reddit WHERE subreddit IN ({placeholders(len(config.TOURISM_SUBREDDITS))}) AND {clean}""",
        [config.H2_PLACE_PATTERNS["chernobyl"], config.H2_PLACE_PATTERNS["dubrovnik"]] + list(config.TOURISM_SUBREDDITS) + clean_params,
    )
    con.execute("CREATE OR REPLACE TABLE fandom_first AS SELECT author, MIN(ts) AS first_ts FROM src WHERE subreddit IN (" + placeholders(len(FANDOM_ALL)) + ") GROUP BY author", FANDOM_ALL)
    for name, spec in config.H2_COHORTS.items():
        subs = list(spec["subreddits"])
        start = ts_of(spec["entry_from"])
        con.execute(
            f"""CREATE OR REPLACE TABLE entry_{name} AS
SELECT author, MIN(ts) AS entry FROM src
WHERE subreddit IN ({placeholders(len(subs))}) AND ts >= ?
GROUP BY author""",
            subs + [start],
        )
        if spec["control"] is None:
            con.execute(f"DELETE FROM entry_{name} WHERE author IN (SELECT e.author FROM entry_{name} e JOIN fandom_first f USING (author) WHERE f.first_ts < e.entry)")
        con.execute(
            f"""CREATE OR REPLACE TABLE feat_{name} AS
SELECT e.author, e.entry,
  strftime(to_timestamp(e.entry), '%Y-%m') AS entry_month,
  (SELECT COUNT(*) FROM src s WHERE s.author = e.author AND s.ts < e.entry) AS activity,
  (SELECT MIN(t.ts) FROM tour t WHERE t.author = e.author AND t.ts < e.entry) AS first_tour_before,
  (SELECT MIN(t.ts) FROM tour t WHERE t.author = e.author AND t.ts > e.entry) AS first_tour_after,
  (SELECT MIN(t.ts) FROM tour t WHERE t.author = e.author AND t.ts > e.entry AND t.place_chernobyl) AS first_place_chernobyl_after,
  (SELECT MIN(t.ts) FROM tour t WHERE t.author = e.author AND t.ts > e.entry AND t.place_dubrovnik) AS first_place_dubrovnik_after
FROM entry_{name} e"""
        )
        print(name, con.execute(f"SELECT COUNT(*) FROM feat_{name}").fetchone()[0], flush=True)


def legacy(con):
    df = con.execute(
        """
WITH target_travel AS (
  SELECT author, MIN(created_utc) AS first_travel_ts FROM reddit
  WHERE subreddit_group IN ('travel', 'destination_regional') AND year_month >= '2019-05' GROUP BY author),
chernobyl_authors AS (
  SELECT author, MIN(created_utc) AS first_show_ts FROM reddit
  WHERE subreddit IN ('chernobyltv', 'chernobyl', 'tvchernobyl') AND year_month >= '2019-05' GROUP BY author),
got_authors AS (
  SELECT author, MIN(created_utc) AS first_show_ts FROM reddit
  WHERE subreddit = 'gameofthrones' AND year_month >= '2019-05' GROUP BY author),
movies_control AS (
  SELECT author, MIN(created_utc) AS first_show_ts FROM reddit
  WHERE subreddit = 'movies' AND year_month >= '2019-05'
    AND author NOT IN (SELECT author FROM chernobyl_authors)
    AND NOT regexp_matches(lower(title || ' ' || text), '\\b(chernobyl|pripyat)\\b')
  GROUP BY author)
SELECT 'Chernobyl' AS cohort, COUNT(*) AS total_authors, SUM(CASE WHEN t.first_travel_ts > c.first_show_ts THEN 1 ELSE 0 END) AS converted
FROM chernobyl_authors c LEFT JOIN target_travel t ON c.author = t.author
UNION ALL
SELECT 'Game of Thrones', COUNT(*), SUM(CASE WHEN t.first_travel_ts > g.first_show_ts THEN 1 ELSE 0 END)
FROM got_authors g LEFT JOIN target_travel t ON g.author = t.author
UNION ALL
SELECT 'Control: r/movies (no Chernobyl)', COUNT(*), SUM(CASE WHEN t.first_travel_ts > m.first_show_ts THEN 1 ELSE 0 END)
FROM movies_control m LEFT JOIN target_travel t ON m.author = t.author
"""
    ).df()
    df["rate_pct"] = df.converted / df.total_authors * 100
    df["expected_pct"] = df.cohort.map(config.H2_LEGACY_EXPECTED_PCT)
    df["reproduced"] = (df.rate_pct - df.expected_pct).abs() < 0.001
    return df


def mh_rr(strata):
    r = s = p = 0.0
    for a, n1, c, n0 in strata:
        n = n1 + n0
        if n == 0:
            continue
        r += a * n0 / n
        s += c * n1 / n
        p += (n1 * n0 * (a + c) - a * c * n) / n**2
    if r == 0 or s == 0:
        return None, None, None
    rr = r / s
    se = math.sqrt(p / (r * s))
    return rr, rr * math.exp(-Z * se), rr * math.exp(Z * se)


def crude(a, n1, c, n0):
    p1, p0 = a / n1, c / n0
    rd = p1 - p0
    se_rd = math.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)
    if a == 0 or c == 0:
        return p1, p0, None, None, None, rd, rd - Z * se_rd, rd + Z * se_rd
    rr = p1 / p0
    se = math.sqrt(1 / a - 1 / n1 + 1 / c - 1 / n0)
    return p1, p0, rr, rr * math.exp(-Z * se), rr * math.exp(Z * se), rd, rd - Z * se_rd, rd + Z * se_rd


def activity_bin(x):
    lo, hi = config.H2_ACTIVITY_BINS
    if x <= lo:
        return f"{lo}"
    if x <= hi:
        return f"{lo + 1}-{hi}"
    return f"{hi + 1}+"


def r4(v):
    return None if v is None else round(float(v), 4)


def analyze(con):
    feats = {name: con.execute(f"SELECT * FROM feat_{name}").df() for name in config.H2_COHORTS}
    for f in feats.values():
        f["activity_bin"] = f.activity.apply(activity_bin)
        f["new_author"] = f.first_tour_before.isna()
    versions = {
        "B_new_authors": lambda f: f[f.new_author],
        "A_all_authors": lambda f: f,
    }
    outcomes = {
        "tourism_any": "first_tour_after",
        "tourism_place": None,
    }
    rows, cumulative = [], []
    comparisons = [(c, spec["control"]) for c, spec in config.H2_COHORTS.items() if spec["control"] is not None]
    comparisons += list(config.H2_DIRECT_COMPARISONS)
    for cohort, control_name in comparisons:
        spec = {"control": control_name}
        place_col = "first_place_dubrovnik_after" if cohort == "got" else "first_place_chernobyl_after"
        for version, select in versions.items():
            for outcome, col in outcomes.items():
                col = col or place_col
                for horizon in config.SENSITIVITY_HORIZONS_DAYS:
                    cut = END_TS - horizon * DAY
                    t = select(feats[cohort])
                    c = select(feats[spec["control"]])
                    t = t[t.entry <= cut]
                    c = c[c.entry <= cut]
                    tc = ((t[col] - t.entry) <= horizon * DAY) & t[col].notna()
                    cc = ((c[col] - c.entry) <= horizon * DAY) & c[col].notna()
                    a, n1, k, n0 = int(tc.sum()), len(t), int(cc.sum()), len(c)
                    p1, p0, rr, rlo, rhi, rd, dlo, dhi = crude(a, n1, k, n0)
                    t2 = t.assign(conv=tc.astype(int))
                    c2 = c.assign(conv=cc.astype(int))
                    strata = []
                    keys = sorted(set(zip(t2.entry_month, t2.activity_bin)) | set(zip(c2.entry_month, c2.activity_bin)))
                    for em, ab in keys:
                        ts_ = t2[(t2.entry_month == em) & (t2.activity_bin == ab)]
                        cs_ = c2[(c2.entry_month == em) & (c2.activity_bin == ab)]
                        if len(ts_) and len(cs_):
                            strata.append((int(ts_.conv.sum()), len(ts_), int(cs_.conv.sum()), len(cs_)))
                    mh, mlo, mhi = mh_rr(strata)
                    rows.append(
                        {
                            "cohort": cohort,
                            "control": spec["control"],
                            "version": version,
                            "outcome": outcome,
                            "horizon_days": horizon,
                            "n_cohort": n1,
                            "converted_cohort": a,
                            "rate_cohort_pct": r4(p1 * 100),
                            "n_control": n0,
                            "converted_control": k,
                            "rate_control_pct": r4(p0 * 100),
                            "rr_crude": r4(rr),
                            "rr_crude_low": r4(rlo),
                            "rr_crude_high": r4(rhi),
                            "rd_pct": r4(rd * 100),
                            "rd_low_pct": r4(dlo * 100),
                            "rd_high_pct": r4(dhi * 100),
                            "rr_mh": r4(mh),
                            "rr_mh_low": r4(mlo),
                            "rr_mh_high": r4(mhi),
                            "n_strata": len(strata),
                            "share_new_authors_cohort": r4(feats[cohort][feats[cohort].entry <= cut].new_author.mean()),
                            "share_new_authors_control": r4(feats[spec["control"]][feats[spec["control"]].entry <= cut].new_author.mean()),
                            "primary": cohort == config.H2_PRIMARY["cohort"] and version == config.H2_PRIMARY["version"] and horizon == config.H2_PRIMARY["horizon"] and outcome == "tourism_any" and spec["control"] == config.H2_COHORTS[cohort]["control"],
                        }
                    )
                    if horizon == config.PRIMARY_HORIZON_DAYS and outcome == "tourism_any" and spec["control"] == config.H2_COHORTS[cohort]["control"]:
                        for group_name, g, flag in (("cohort", t, tc), ("control", c, cc)):
                            delay = (g[col] - g.entry) / DAY
                            for d in (7, 14, 30, 60):
                                cumulative.append(
                                    {
                                        "cohort": cohort,
                                        "version": version,
                                        "group": group_name,
                                        "day": d,
                                        "share_pct": r4(((delay <= d) & g[col].notna()).mean() * 100),
                                        "n": len(g),
                                    }
                                )
    return pd.DataFrame(rows), pd.DataFrame(cumulative)


con = connect()
if args.stage in ("build", "all"):
    build(con)
legacy_df = None
if args.stage in ("legacy", "all"):
    legacy_df = legacy(con)
    print(legacy_df.to_string(index=False))
    legacy_df.to_csv(config.RESULTS_DIR / "h2_legacy_reproduction.csv", index=False)
if args.stage in ("analyze", "all"):
    rows, cumulative = analyze(con)
    rows.to_csv(config.RESULTS_DIR / "h2_cohorts.csv", index=False)
    cumulative.to_csv(config.RESULTS_DIR / "h2_cumulative.csv", index=False)
    if legacy_df is None and (config.RESULTS_DIR / "h2_legacy_reproduction.csv").exists():
        legacy_df = pd.read_csv(config.RESULTS_DIR / "h2_legacy_reproduction.csv")
    p = config.H2_PRIMARY
    primary = rows[rows.primary].to_dict(orient="records")
    metrics_path = config.METRICS_FILE
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    metrics["h2"] = {
        "primary": {"definition": p, "result": primary[0] if primary else None},
        "rows": rows.to_dict(orient="records"),
        "cumulative": cumulative.to_dict(orient="records"),
        "legacy_reproduction": None if legacy_df is None else legacy_df.to_dict(orient="records"),
        "notes": [
            "Entry: first record of an author in the cohort subreddits on or after the entry date (Chernobyl and Sopranos 2019-05-06, Game of Thrones 2019-04-14).",
            "Conversion: first record in travel, solotravel or roadtrip after entry, within the horizon. Only authors whose entry leaves the full horizon before 2019-10-31 are included.",
            "Version B (primary) keeps only authors with no tourism record before entry anywhere in the data; the data have no November 2018 to February 2019, so earlier tourism activity can be missed.",
            "Control: authors of movies and television, entry from the same date as the compared cohort, excluding authors who had a record in any fandom subreddit (chernobyltv, chernobyl, tvchernobyl, gameofthrones, thesopranos) before their entry; later fandom activity does not exclude them.",
            "Direct comparisons: Chernobyl cohorts against the Sopranos cohort (negative control of a TV fandom not linked to a destination).",
            "Primary estimate is flagged primary=True; all other rows (versions, outcomes, horizons 30 and 90, other cohorts) are sensitivity analyses, about 60 estimates without multiplicity correction.",
            "rr_mh: Mantel-Haenszel risk ratio stratified by entry month and activity before entry in all source subreddits (0, 1-5, 6+ records), Greenland-Robins variance. Overall Reddit activity outside the dataset is not observed.",
            "tourism_place: conversion counted only if the tourism record mentions Chernobyl, Pripyat, Ukraine or Kyiv (Chernobyl and Sopranos cohorts) or Dubrovnik or Croatia (Game of Thrones).",
        ],
    }
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.set_option("display.width", 250)
    show = rows[(rows.horizon_days == 60)][["cohort", "version", "outcome", "n_cohort", "converted_cohort", "rate_cohort_pct", "n_control", "rate_control_pct", "rr_crude", "rr_crude_low", "rr_crude_high", "rr_mh", "rr_mh_low", "rr_mh_high", "rd_pct"]]
    print(show.to_string(index=False))
