import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

parser = argparse.ArgumentParser()
parser.add_argument("--parquet", default=str(config.MASTER_PARQUET))
parser.add_argument("--db", default=str(config.TMP_DIR / "h3_placebo.duckdb"))
parser.add_argument("--stage", choices=["build", "analyze", "all"], default="all")
args = parser.parse_args()

Z = stats.norm.ppf((1 + config.CONFIDENCE_LEVEL) / 2)
DAY = 86400
L = config.PLACEBO_LOOKBACK_DAYS * DAY
H = config.PLACEBO_HORIZON_DAYS * DAY
CONTROL = tuple(config.H2_COHORTS["control_may"]["subreddits"])
FANDOM = tuple(sorted({s for c in ("chernobyl_all", "got", "sopranos") for s in config.H2_COHORTS[c]["subreddits"]}))
SOURCE = tuple(sorted(set(FANDOM) | set(CONTROL)))
MIN_EVENTS = 10


def ts_of(day):
    return int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp())


def ph(n):
    return ", ".join(["?"] * n)


def connect():
    con = duckdb.connect(args.db)
    con.execute("SET memory_limit='2GB'")
    con.execute(f"SET temp_directory='{(config.TMP_DIR / 'duck').as_posix()}'")
    con.execute("SET threads=4")
    pq = str(Path(args.parquet)).replace("'", "''")
    con.execute(f"CREATE OR REPLACE VIEW reddit AS SELECT * FROM read_parquet('{pq}')")
    return con


def build(con):
    if con.execute("SELECT COUNT(*) FROM reddit").fetchone()[0] != config.EXPECTED_ROWS:
        raise SystemExit("Wrong dataset")
    clean = f"author IS NOT NULL AND lower(author) NOT IN ({ph(len(config.EXCLUDED_AUTHORS))}) AND NOT regexp_matches(lower(author), ?)"
    cp = list(config.EXCLUDED_AUTHORS) + [config.BOT_NAME_PATTERN]
    con.execute(f"CREATE OR REPLACE TABLE src AS SELECT author, subreddit, created_utc AS ts FROM reddit WHERE subreddit IN ({ph(len(SOURCE))}) AND {clean}", list(SOURCE) + cp)
    con.execute(f"CREATE OR REPLACE TABLE tour AS SELECT author, created_utc AS ts FROM reddit WHERE subreddit IN ({ph(len(config.TOURISM_SUBREDDITS))}) AND {clean}", list(config.TOURISM_SUBREDDITS) + cp)
    print("src", con.execute("SELECT COUNT(*) FROM src").fetchone()[0], "tour", con.execute("SELECT COUNT(*) FROM tour").fetchone()[0], flush=True)


def features(con, subs, start, end, obs_end):
    s, e = ts_of(start), ts_of(end) + DAY - 1
    con.execute(
        f"""CREATE OR REPLACE TEMP TABLE ent AS
SELECT author, MIN(ts) AS entry FROM src WHERE subreddit IN ({ph(len(subs))}) AND ts >= ? AND ts <= ? GROUP BY author""",
        list(subs) + [s, e],
    )
    exclude = SOURCE
    q = f"""
SELECT e.author, e.entry, strftime(to_timestamp(e.entry), '%Y-%m') AS entry_month,
  (SELECT COUNT(*) FROM src x WHERE x.author = e.author AND x.ts >= e.entry - {L} AND x.ts < e.entry) AS activity,
  (SELECT COUNT(*) FROM src x WHERE x.author = e.author AND x.ts >= e.entry - {L} AND x.ts < e.entry AND x.subreddit IN ({ph(len(exclude))})) AS prior_own,
  (SELECT COUNT(*) FROM tour t WHERE t.author = e.author AND t.ts >= e.entry - {L} AND t.ts < e.entry) AS prior_tour,
  (SELECT MIN(t.ts) FROM tour t WHERE t.author = e.author AND t.ts > e.entry) AS first_tour_after
FROM ent e"""
    f = con.execute(q, list(exclude)).df()
    if len(f) and (f.entry + H).max() > ts_of(obs_end) + DAY - 1:
        raise SystemExit("Horizon exceeds observation window")
    f = f[(f.prior_own == 0) & (f.prior_tour == 0)].copy()
    f["conv"] = ((f.first_tour_after - f.entry) <= H) & f.first_tour_after.notna()
    lo, hi = config.H2_ACTIVITY_BINS
    f["activity_bin"] = pd.cut(f.activity, [-1, lo, hi, float("inf")], labels=[f"{lo}", f"{lo + 1}-{hi}", f"{hi + 1}+"]).astype(str)
    return f


def mh(t, c):
    r = s = p = 0.0
    k = used_t = used_c = 0
    for key in sorted(set(zip(t.entry_month, t.activity_bin)) | set(zip(c.entry_month, c.activity_bin))):
        ts_ = t[(t.entry_month == key[0]) & (t.activity_bin == key[1])]
        cs_ = c[(c.entry_month == key[0]) & (c.activity_bin == key[1])]
        if len(ts_) == 0 or len(cs_) == 0:
            continue
        a, n1, b, n0 = int(ts_.conv.sum()), len(ts_), int(cs_.conv.sum()), len(cs_)
        n = n1 + n0
        used_t += n1
        used_c += n0
        r += a * n0 / n
        s += b * n1 / n
        p += (n1 * n0 * (a + b) - a * b * n) / n**2
        k += 1
    if r == 0 or s == 0:
        return None, None, None, None, k, used_t, used_c
    rr = r / s
    se = math.sqrt(p / (r * s))
    return rr, rr * math.exp(-Z * se), rr * math.exp(Z * se), se, k, used_t, used_c


def summarize(label, cohort, year, t, c):
    rr, lo, hi, se, k, used_t, used_c = mh(t, c)
    events = int(t.conv.sum())
    descriptive = events < MIN_EVENTS
    if descriptive:
        rr = lo = hi = se = None
    p1, p0 = t.conv.mean(), c.conv.mean()
    cp = stats.binomtest(events, len(t)).proportion_ci(config.CONFIDENCE_LEVEL, method="exact")
    rd = p1 - p0
    se_rd = math.sqrt(p1 * (1 - p1) / len(t) + p0 * (1 - p0) / len(c))
    return {
        "analysis": label, "cohort": cohort, "year": year,
        "n_cohort": len(t), "events_cohort": int(t.conv.sum()), "rate_cohort_pct": round(100 * p1, 4), "rate_cohort_exact_low_pct": round(100 * cp.low, 4), "rate_cohort_exact_high_pct": round(100 * cp.high, 4),
        "n_control": len(c), "events_control": int(c.conv.sum()), "rate_control_pct": round(100 * p0, 4),
        "rd_pp": round(100 * rd, 4), "rd_low_pp": round(100 * (rd - Z * se_rd), 4), "rd_high_pp": round(100 * (rd + Z * se_rd), 4),
        "rr_mh": None if rr is None else round(rr, 4), "rr_low": None if lo is None else round(lo, 4), "rr_high": None if hi is None else round(hi, 4),
        "se_log_rr": None if se is None else round(se, 5), "n_strata": k, "n_cohort_in_strata": used_t, "n_control_in_strata": used_c, "descriptive_only": descriptive,
        "p_two_sided": None if se is None else round(float(2 * stats.norm.sf(abs(math.log(rr) / se))), 4),
    }


def ratio(row19, row18, label):
    d = math.log(row19["rr_mh"]) - math.log(row18["rr_mh"])
    se = math.sqrt(row19["se_log_rr"] ** 2 + row18["se_log_rr"] ** 2)
    return {
        "analysis": label, "cohort": row19["cohort"],
        "rr_ratio_2019_over_2018": round(math.exp(d), 4),
        "low": round(math.exp(d - Z * se), 4), "high": round(math.exp(d + Z * se), 4),
        "p_two_sided": round(float(2 * stats.norm.sf(abs(d / se))), 4),
    }


def analyze(con):
    rows, ratios, overlap = [], [], []
    cache = {}
    for cohort, subs in config.PLACEBO_COHORTS.items():
        for year in (2018, 2019):
            start, end, obs = config.PLACEBO_WINDOWS[(cohort, year)]
            t = features(con, subs, start, end, obs)
            c = features(con, CONTROL, start, end, obs)
            cache[(cohort, year)] = (t, c)
            rows.append(summarize("main", cohort, year, t, c))
            print(rows[-1], flush=True)
        r18 = next(r for r in rows if r["analysis"] == "main" and r["cohort"] == cohort and r["year"] == 2018)
        r19 = next(r for r in rows if r["analysis"] == "main" and r["cohort"] == cohort and r["year"] == 2019)
        if r18["se_log_rr"] and r19["se_log_rr"]:
            ratios.append(ratio(r19, r18, "main"))
        start, end, obs = config.PLACEBO_CALENDAR_CHECK_2019
        t = features(con, subs, start, end, obs)
        c = features(con, CONTROL, start, end, obs)
        cal = summarize("calendar_jun_aug_2019", cohort, 2019, t, c)
        rows.append(cal)
        if cal["se_log_rr"] and r18["se_log_rr"]:
            ratios.append(ratio(cal, r18, "calendar_jun_aug_2019"))
        t18, c18 = cache[(cohort, 2018)]
        t19, c19 = cache[(cohort, 2019)]
        shared_t = set(t19.author) & set(t18.author)
        shared_c = set(c19.author) & set(c18.author)
        overlap.append({"cohort": cohort, "share_2019_cohort_in_2018": round(len(shared_t) / len(t19), 4), "share_2019_control_in_2018": round(len(shared_c) / len(c19), 4)})
        nt, nc = t19[~t19.author.isin(shared_t)], c19[~c19.author.isin(shared_c)]
        no = summarize("2019_without_2018_authors", cohort, 2019, nt, nc)
        rows.append(no)
        if no["se_log_rr"] and r18["se_log_rr"]:
            ratios.append(ratio(no, r18, "2019_without_2018_authors"))
    out = pd.DataFrame(rows)
    out.to_csv(config.RESULTS_DIR / "h3_placebo_2018.csv", index=False)
    pd.DataFrame(ratios).to_csv(config.RESULTS_DIR / "h3_placebo_2018_ratios.csv", index=False)
    metrics = json.loads(config.METRICS_FILE.read_text(encoding="utf-8"))
    metrics["h3_placebo_2018"] = {
        "rows": out.where(out.notna(), None).to_dict(orient="records"),
        "ratios": ratios,
        "overlap": overlap,
        "notes": [
            "Placebo year for the transition analysis (presentation H3, code h2). Symmetric definition in both years: entry = first record in the cohort subreddits within the entry window; new = no record in any source subreddit (fandoms, movies, television) and no tourism record in the 31 days before entry, the same rule for cohort and control; strata = entry month (activity strata are degenerate under this rule).",
            "Cohorts with fewer than 10 events are descriptive only: no risk ratio, no ratio of risk ratios; the cohort rate has an exact Clopper-Pearson interval. Rates and risk differences use all authors; risk ratios use authors in strata where both groups are present (counts in n_*_in_strata).",
            "Entry windows: 2018 from 2018-06-01 (May serves as lookback), 2019 from the premiere date (got 2019-04-14, chernobyl 2019-05-06); all entries until 09-01, event = first record in travel, solotravel or roadtrip within 60 days.",
            "This definition is looser than the primary estimate (new over all available history), so 2019 values here differ from h2_cohorts.csv; compare 2018 only with the 2019 rows of this file.",
            "Ratio of risk ratios assumes independence of the two years; overlap of authors makes it conservative.",
        ],
    }
    config.METRICS_FILE.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(out.to_string(index=False))
    print(pd.DataFrame(ratios).to_string(index=False))
    print(overlap)


con = connect()
if args.stage in ("build", "all"):
    build(con)
if args.stage in ("analyze", "all"):
    analyze(con)
