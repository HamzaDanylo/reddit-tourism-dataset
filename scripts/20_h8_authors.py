import argparse
import json
import math
import sys
from pathlib import Path

import duckdb
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

Z = stats.norm.ppf((1 + config.CONFIDENCE_LEVEL) / 2)
COMPARE_PATTERN = r"\b(lviv|lvov|odesa|odessa|krakow|kraków|cracow)\b"
FANDOM = ("chernobyltv", "tvchernobyl", "chernobyl")

parser = argparse.ArgumentParser()
parser.add_argument("--parquet", default=str(config.MASTER_PARQUET))
args = parser.parse_args()


def placeholders(n):
    return ", ".join(["?"] * n)


def wilson(x, n):
    p = x / n
    d = 1 + Z**2 / n
    c = (p + Z**2 / (2 * n)) / d
    h = Z * math.sqrt(p * (1 - p) / n + Z**2 / (4 * n**2)) / d
    return p, c - h, c + h


con = duckdb.connect()
con.execute("SET memory_limit='2GB'")
con.execute(f"SET temp_directory='{(config.TMP_DIR / 'duck').as_posix()}'")
pq = str(args.parquet).replace("'", "''")
con.execute(f"CREATE VIEW reddit AS SELECT * FROM read_parquet('{pq}')")
if con.execute("SELECT COUNT(*) FROM reddit").fetchone()[0] != config.EXPECTED_ROWS:
    raise SystemExit("Wrong dataset")
clean = f"author IS NOT NULL AND lower(author) NOT IN ({placeholders(len(config.EXCLUDED_AUTHORS))}) AND NOT regexp_matches(lower(author), ?)"
cp = list(config.EXCLUDED_AUTHORS) + [config.BOT_NAME_PATTERN]
post = list(config.POST_PREMIERE_MONTHS)
con.execute(
    f"""CREATE TEMP TABLE t AS SELECT author,
  bool_or(regexp_matches(lower(COALESCE(title,'')||' '||COALESCE(text,'')), ?)) AS ch,
  bool_or(regexp_matches(lower(COALESCE(title,'')||' '||COALESCE(text,'')), ?)) AS cmp
FROM reddit WHERE subreddit IN ({placeholders(len(config.TOURISM_SUBREDDITS))}) AND year_month IN ({placeholders(len(post))}) AND {clean}
GROUP BY author""",
    [config.CHERNOBYL_PATTERN, COMPARE_PATTERN] + list(config.TOURISM_SUBREDDITS) + post + cp,
)
con.execute(f"CREATE TEMP TABLE f AS SELECT DISTINCT author FROM reddit WHERE subreddit IN ({placeholders(len(FANDOM))}) AND {clean}", list(FANDOM) + cp)
res = con.execute(
    """SELECT grp, COUNT(*) n, SUM((author IN (SELECT author FROM f))::INT) fan FROM (
  SELECT author, 'A_chernobyl' grp FROM t WHERE ch
  UNION ALL SELECT author, 'B_compare' FROM t WHERE cmp AND NOT ch
  UNION ALL SELECT author, 'C_all_tourism' FROM t) GROUP BY grp ORDER BY grp"""
).df()
r = res.set_index("grp")
a, na = int(r.loc["A_chernobyl", "fan"]), int(r.loc["A_chernobyl", "n"])
b, nb = int(r.loc["B_compare", "fan"]), int(r.loc["B_compare", "n"])
pa, la, ua = wilson(a, na)
pb, lb, ub = wilson(b, nb)
d = pa - pb
lo = d - math.sqrt((pa - la) ** 2 + (ub - pb) ** 2)
hi = d + math.sqrt((ua - pa) ** 2 + (pb - lb) ** 2)
p = stats.fisher_exact([[a, na - a], [b, nb - b]], alternative="greater")[1]
fan_only_show = con.execute("SELECT COUNT(*) FROM t WHERE ch AND author IN (SELECT DISTINCT author FROM reddit WHERE subreddit IN ('chernobyltv','tvchernobyl'))").fetchone()[0]
breakdown = {}
for label, subs in (("show_subreddits", ("chernobyltv", "tvchernobyl")), ("place_subreddit", ("chernobyl",))):
    con.execute(f"CREATE OR REPLACE TEMP TABLE g AS SELECT DISTINCT author FROM reddit WHERE subreddit IN ({placeholders(len(subs))}) AND {clean}", list(subs) + cp)
    xa = con.execute("SELECT COUNT(*) FROM t WHERE ch AND author IN (SELECT author FROM g)").fetchone()[0]
    xb = con.execute("SELECT COUNT(*) FROM t WHERE cmp AND NOT ch AND author IN (SELECT author FROM g)").fetchone()[0]
    breakdown[label] = {"A": int(xa), "nA": na, "B": int(xb), "nB": nb, "fisher_p_one_sided": round(float(stats.fisher_exact([[xa, na - xa], [xb, nb - xb]], alternative="greater")[1]), 4)}
out = {
    "groups": res.to_dict(orient="records"),
    "share_A_pct": round(pa * 100, 2),
    "share_A_ci_pct": [round(la * 100, 2), round(ua * 100, 2)],
    "share_B_pct": round(pb * 100, 2),
    "share_B_ci_pct": [round(lb * 100, 2), round(ub * 100, 2)],
    "diff_pp": round(d * 100, 2),
    "diff_ci_pp": [round(lo * 100, 2), round(hi * 100, 2)],
    "fisher_p_one_sided": round(float(p), 4),
    "A_authors_with_show_subreddit_activity": int(fan_only_show),
    "breakdown_show_vs_place": breakdown,
    "share_all_tourism_authors_pct": round(r.loc["C_all_tourism", "fan"] / r.loc["C_all_tourism", "n"] * 100, 3),
}
out["verdict"] = "refuted" if (pa >= 0.20 or (d >= 0.10 and p < 0.05)) else "supported"
out["interpretation"] = "Formally supported (share below 20% and point difference below 10 pp), but the 95% interval of the difference reaches above 10 pp and the significant Fisher test means Chernobyl authors are over-represented among community members. The over-representation comes from r/chernobyl (the place community); authors from the show subreddits are not over-represented."
out["deviations"] = [
    "Comparison pattern also includes lvov and cracow spellings, not listed in the preregistration.",
    "Community activity counts the whole data period (2018-05..2019-10), so it includes activity after the first Chernobyl mention, as preregistered; restricting to activity before the first mention leaves the conclusion unchanged (reviewer check: 9/129 vs 11/674).",
]
metrics = json.loads(config.METRICS_FILE.read_text(encoding="utf-8")) if config.METRICS_FILE.exists() else {}
metrics["h8"] = out
config.METRICS_FILE.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=1))
