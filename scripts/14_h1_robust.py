import argparse
import json
import math
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

parser = argparse.ArgumentParser()
parser.add_argument("--parquet", default=str(config.MASTER_PARQUET))
parser.add_argument("--monthly-csv", default=str(config.RESULTS_DIR / "h1_monthly.csv"))
args = parser.parse_args()

Z = stats.norm.ppf((1 + config.CONFIDENCE_LEVEL) / 2)
BASE = list(config.BASELINE_MONTHS)
POST = list(config.POST_PREMIERE_MONTHS)
MONTHS = BASE + list(config.PRE_PREMIERE_MONTHS) + POST


def placeholders(count):
    return ", ".join(["?"] * count)


def pearson_dispersion(x, n):
    x = np.asarray(x, float)
    n = np.asarray(n, float)
    if len(x) < 2 or x.sum() == 0:
        return float("nan"), 0
    p = x.sum() / n.sum()
    expected = n * p
    chi2 = float(((x - expected) ** 2 / (expected * (1 - p))).sum())
    return chi2, len(x) - 1


def katz(x_ref, n_ref, x_tgt, n_tgt):
    if min(x_ref, x_tgt) == 0:
        return None, None
    ratio = (x_tgt / n_tgt) / (x_ref / n_ref)
    se = math.sqrt(1 / x_ref - 1 / n_ref + 1 / x_tgt - 1 / n_tgt)
    return ratio, se


def interval(ratio, se, scale=1.0, q=None):
    if ratio is None:
        return None, None
    q = Z if q is None else q
    return ratio * math.exp(-q * se * scale), ratio * math.exp(q * se * scale)


def pre_months_for(label):
    return list(config.DUBROVNIK_PRE_MONTHS) if "dubrovnik" in label else list(config.PRE_PREMIERE_MONTHS)


def paired_months(rate_2018, rate_2019):
    a = np.asarray(rate_2018, float)
    b = np.asarray(rate_2019, float)
    keep = (a > 0) & (b > 0)
    d = np.log(b[keep] / a[keep])
    if len(d) < 3:
        return None, None, None, int(len(d))
    t = stats.t.ppf((1 + config.CONFIDENCE_LEVEL) / 2, len(d) - 1)
    m = d.mean()
    s = d.std(ddof=1) / math.sqrt(len(d))
    return float(math.exp(m)), float(math.exp(m - t * s)), float(math.exp(m + t * s)), int(len(d))


def r3(v):
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else round(float(v), 3)


def robust_rows(frame, label_cols, specs):
    rows = []
    for keys, g in frame.groupby(label_cols):
        g = g.set_index("year_month")
        for basis, x_col, n_col in specs:
            if not set(BASE + POST) <= set(g.index):
                continue
            xb, nb = g.loc[BASE, x_col], g.loc[BASE, n_col]
            xp, np_ = g.loc[POST, x_col], g.loc[POST, n_col]
            chi_b, df_b = pearson_dispersion(xb, nb)
            chi_p, df_p = pearson_dispersion(xp, np_)
            phi = (chi_b + chi_p) / (df_b + df_p) if df_b + df_p else float("nan")
            ratio, se = katz(int(xb.sum()), int(nb.sum()), int(xp.sum()), int(np_.sum()))
            lo, hi = interval(ratio, se)
            scale = math.sqrt(max(1.0, phi)) if not math.isnan(phi) else 1.0
            tq = stats.t.ppf((1 + config.CONFIDENCE_LEVEL) / 2, df_b + df_p) if df_b + df_p else Z
            alo, ahi = interval(ratio, se, scale, tq)
            label = "_".join(str(k) for k in (keys if isinstance(keys, tuple) else (keys,)))
            pre = [m for m in pre_months_for(label) if m in g.index]
            extra = {}
            if pre:
                xr, nr = int(g.loc[pre, x_col].sum()), int(g.loc[pre, n_col].sum())
                for name, a in (("pre_vs_baseline", katz(int(xb.sum()), int(nb.sum()), xr, nr)), ("post_vs_pre", katz(xr, nr, int(xp.sum()), int(np_.sum())))):
                    lo2, hi2 = interval(a[0], a[1], scale, tq)
                    extra.update({f"{name}_ratio": r3(a[0]), f"{name}_adj_low": r3(lo2), f"{name}_adj_high": r3(hi2)})
                extra["pre_months"] = ",".join(pre)
            pr, plo, phi_hi, pn = paired_months((xb / nb).to_numpy(), (xp / np_).to_numpy())
            row = dict(zip(label_cols, keys if isinstance(keys, tuple) else (keys,)))
            row.update(
                {
                    "basis": basis,
                    "baseline_count": int(xb.sum()),
                    "post_count": int(xp.sum()),
                    "ratio": r3(ratio),
                    "ci_poisson_low": r3(lo),
                    "ci_poisson_high": r3(hi),
                    "dispersion_phi": r3(phi),
                    "phi_baseline": r3(chi_b / df_b if df_b else float("nan")),
                    "phi_post": r3(chi_p / df_p if df_p else float("nan")),
                    "ci_adjusted_low": r3(alo),
                    "ci_adjusted_high": r3(ahi),
                    "paired_month_ratio": r3(pr),
                    "paired_month_low": r3(plo),
                    "paired_month_high": r3(phi_hi),
                    "paired_month_n": pn,
                    **extra,
                }
            )
            rows.append(row)
    return rows


monthly = pd.read_csv(args.monthly_csv)
monthly = monthly[monthly.pattern != "original"]
dispersion_rows = robust_rows(
    monthly,
    ["case", "population", "pattern"],
    [("authors", "mention_authors", "active_authors"), ("records", "mention_records", "records")],
)

con = duckdb.connect()
con.execute("SET memory_limit='2GB'")
con.execute(f"SET temp_directory='{(config.TMP_DIR / 'duck').as_posix()}'")
parquet_sql = str(Path(args.parquet)).replace("'", "''")
con.execute(f"CREATE VIEW reddit AS SELECT * FROM read_parquet('{parquet_sql}')")
total_rows = con.execute("SELECT COUNT(*) FROM reddit").fetchone()[0]
if total_rows != config.EXPECTED_ROWS:
    raise SystemExit(f"Wrong dataset: {total_rows:,} rows, expected {config.EXPECTED_ROWS:,}.")

flags = {"chernobyl_main": config.CHERNOBYL_PATTERN, "dubrovnik_main": config.DUBROVNIK_PATTERN}
for case, groups in config.CONTROL_GROUPS.items():
    for group, cities in groups.items():
        for city, pattern in cities.items():
            flags[f"ctrl_{case}_{group}_{city}"] = pattern
for case, cities in config.SPILLOVER_PATTERNS.items():
    for city, pattern in cities.items():
        flags[f"spill_{case}_{city}"] = pattern
flag_sql = ",\n  ".join(f"regexp_matches(t, ?) AS {name}" for name in flags)
con.execute(
    f"""
CREATE TEMP TABLE tb AS
SELECT year_month, author, thread,
  {flag_sql}
FROM (
  SELECT year_month, author,
    CASE WHEN content_type = 'submission' THEN 't3_' || id ELSE link_id END AS thread,
    lower(COALESCE(title, '') || ' ' || COALESCE(text, '')) AS t
  FROM reddit
  WHERE subreddit IN ({placeholders(len(config.TOURISM_SUBREDDITS))})
    AND year_month IN ({placeholders(len(MONTHS))})
    AND author IS NOT NULL
    AND lower(author) NOT IN ({placeholders(len(config.EXCLUDED_AUTHORS))})
    AND NOT regexp_matches(lower(author), ?)
)
""",
    list(flags.values()) + list(config.TOURISM_SUBREDDITS) + MONTHS + list(config.EXCLUDED_AUTHORS) + [config.BOT_NAME_PATTERN],
)
for case, groups in config.CONTROL_GROUPS.items():
    for group, cities in groups.items():
        names = [f"ctrl_{case}_{group}_{c}" for c in cities]
        con.execute(f"ALTER TABLE tb ADD COLUMN ctrl_{case}_{group}_any BOOLEAN")
        con.execute(f"UPDATE tb SET ctrl_{case}_{group}_any = {' OR '.join(names)}")
        flags[f"ctrl_{case}_{group}_any"] = None
exclusive = {
    "chernobyl_excl_ua": "chernobyl_main AND NOT ctrl_chernobyl_ukraine_any AND NOT spill_chernobyl_kyiv",
    "ctrl_chernobyl_ukraine_excl": "ctrl_chernobyl_ukraine_any AND NOT chernobyl_main",
    "ctrl_dubrovnik_adriatic_excl": "ctrl_dubrovnik_adriatic_any AND NOT dubrovnik_main",
}
for name, expr in exclusive.items():
    con.execute(f"ALTER TABLE tb ADD COLUMN {name} BOOLEAN")
    con.execute(f"UPDATE tb SET {name} = {expr}")
    flags[name] = None

parts = []
for name in flags:
    parts.append(
        f"SUM({name}::INT) AS {name}__records, COUNT(DISTINCT CASE WHEN {name} THEN author END) AS {name}__authors, COUNT(DISTINCT CASE WHEN {name} THEN thread END) AS {name}__threads"
    )
wide = con.execute(
    f"""
SELECT year_month, COUNT(*) AS records, COUNT(DISTINCT author) AS active_authors, COUNT(DISTINCT thread) AS active_threads,
  {', '.join(parts)}
FROM tb GROUP BY year_month ORDER BY year_month
"""
).df()

long_rows = []
for name in flags:
    for row in wide.itertuples():
        long_rows.append(
            {
                "flag": name,
                "year_month": row.year_month,
                "records": row.records,
                "active_authors": row.active_authors,
                "active_threads": row.active_threads,
                "mention_records": getattr(row, f"{name}__records"),
                "mention_authors": getattr(row, f"{name}__authors"),
                "mention_threads": getattr(row, f"{name}__threads"),
            }
        )
tourism_flags = pd.DataFrame(long_rows)
tourism_flags.to_csv(config.RESULTS_DIR / "h1_tourism_destinations_monthly.csv", index=False)

destination_rows = robust_rows(
    tourism_flags,
    ["flag"],
    [
        ("authors", "mention_authors", "active_authors"),
        ("threads", "mention_threads", "active_threads"),
        ("records", "mention_records", "records"),
    ],
)
dest = pd.DataFrame(destination_rows)

did_rows = []
pairs = [(c, g, f"{c}_main", f"ctrl_{c}_{g}_any") for c, gs in config.CONTROL_GROUPS.items() for g in gs]
pairs += [
    ("chernobyl", "ukraine_exclusive", "chernobyl_excl_ua", "ctrl_chernobyl_ukraine_excl"),
    ("dubrovnik", "adriatic_exclusive", "dubrovnik_main", "ctrl_dubrovnik_adriatic_excl"),
]
for case, group, treated_flag, control_flag in pairs:
    treated = tourism_flags[tourism_flags.flag == treated_flag].set_index("year_month")
    control = tourism_flags[tourism_flags.flag == control_flag].set_index("year_month")
    for basis, x_col, n_col in [("authors", "mention_authors", "active_authors"), ("threads", "mention_threads", "active_threads")]:
        r_t, se_t = katz(int(treated.loc[BASE, x_col].sum()), int(treated.loc[BASE, n_col].sum()), int(treated.loc[POST, x_col].sum()), int(treated.loc[POST, n_col].sum()))
        r_c, se_c = katz(int(control.loc[BASE, x_col].sum()), int(control.loc[BASE, n_col].sum()), int(control.loc[POST, x_col].sum()), int(control.loc[POST, n_col].sum()))
        phi_t = dest[(dest.flag == treated_flag) & (dest.basis == basis)].dispersion_phi.iloc[0]
        phi_c = dest[(dest.flag == control_flag) & (dest.basis == basis)].dispersion_phi.iloc[0]
        if r_t is None or r_c is None:
            continue
        did = r_t / r_c
        se = math.sqrt(se_t**2 * max(1.0, phi_t) + se_c**2 * max(1.0, phi_c))
        tq = stats.t.ppf((1 + config.CONFIDENCE_LEVEL) / 2, 2 * (len(BASE) - 1))
        d = []
        for b_m, p_m in zip(BASE, POST):
            rt_b = treated.loc[b_m, x_col] / treated.loc[b_m, n_col]
            rt_p = treated.loc[p_m, x_col] / treated.loc[p_m, n_col]
            rc_b = control.loc[b_m, x_col] / control.loc[b_m, n_col]
            rc_p = control.loc[p_m, x_col] / control.loc[p_m, n_col]
            if min(rt_b, rt_p, rc_b, rc_p) > 0:
                d.append(math.log(rt_p / rt_b) - math.log(rc_p / rc_b))
        d = np.array(d)
        t = stats.t.ppf((1 + config.CONFIDENCE_LEVEL) / 2, len(d) - 1)
        m, s = d.mean(), d.std(ddof=1) / math.sqrt(len(d))
        did_rows.append(
            {
                "case": case,
                "control_group": group,
                "treated_flag": treated_flag,
                "control_flag": control_flag,
                "basis": basis,
                "treated_ratio": r3(r_t),
                "control_ratio": r3(r_c),
                "did_ratio": r3(did),
                "did_ci_adjusted_low": r3(did * math.exp(-tq * se)),
                "did_ci_adjusted_high": r3(did * math.exp(tq * se)),
                "did_paired_month_ratio": r3(math.exp(m)),
                "did_paired_month_low": r3(math.exp(m - t * s)),
                "did_paired_month_high": r3(math.exp(m + t * s)),
                "paired_month_n": int(len(d)),
            }
        )

LOCAL = sorted({sub for subs in config.LOCAL_SUBREDDITS.values() for sub in subs})
local_counts = con.execute(
    f"""
SELECT subreddit, year_month, COUNT(*) AS records, COUNT(DISTINCT author) AS authors
FROM reddit WHERE subreddit IN ({placeholders(len(LOCAL))}) AND year_month IN ({placeholders(len(MONTHS))})
  AND author IS NOT NULL AND lower(author) NOT IN ({placeholders(len(config.EXCLUDED_AUTHORS))}) AND NOT regexp_matches(lower(author), ?)
GROUP BY 1, 2 ORDER BY 1, 2
""",
    LOCAL + MONTHS + list(config.EXCLUDED_AUTHORS) + [config.BOT_NAME_PATTERN],
).df()

primary = {}
p = config.PRIMARY_H1
for case in ("chernobyl", "dubrovnik"):
    hit = [r for r in dispersion_rows if r["case"] == case and r["population"] == p["population"] and r["pattern"] == p["pattern"] and r["basis"] == p["basis"]][0]
    did = {r["control_group"]: r for r in did_rows if r["case"] == case and r["basis"] == p["basis"]}
    primary[case] = {
        "definition": p,
        **{k: hit[k] for k in hit if k not in ("case", "population", "pattern", "basis")},
        "primary_control_group": config.PRIMARY_CONTROL_GROUP[case],
        "did_vs_control_destinations": did,
    }

pd.DataFrame(dispersion_rows).to_csv(config.RESULTS_DIR / "h1_robust_dispersion.csv", index=False)
dest.to_csv(config.RESULTS_DIR / "h1_robust_destinations.csv", index=False)
pd.DataFrame(did_rows).to_csv(config.RESULTS_DIR / "h1_robust_did.csv", index=False)
local_counts.to_csv(config.RESULTS_DIR / "h1_local_subreddit_volume.csv", index=False)

metrics_path = config.METRICS_FILE
metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
metrics["h1_robust"] = {
    "primary": primary,
    "dispersion": dispersion_rows,
    "destinations": destination_rows,
    "did": did_rows,
    "local_subreddit_volume": local_counts.to_dict(orient="records"),
    "notes": [
        "Primary contrast: authors, tourism subreddits, May-October 2019 vs May-October 2018.",
        "phi is the Pearson dispersion of monthly counts around a constant rate within baseline and post, pooled; adjusted intervals widen the Poisson log-ratio interval by sqrt(max(1, phi)) and use a t quantile with the dispersion degrees of freedom. phi also absorbs any trend within a period.",
        "Pre-period contrasts (pre_vs_baseline, post_vs_pre) use March-April 2019 (Dubrovnik: March only) with the same dispersion adjustment; for Chernobyl the rise before the premiere is the main caveat.",
        "Exclusive variants: chernobyl_excl_ua drops records that also mention Lviv, Odesa or Kyiv; ctrl_chernobyl_ukraine_excl drops records that also mention Chernobyl; ctrl_dubrovnik_adriatic_excl drops records that also mention Dubrovnik. DiD intervals assume independence of treated and control counts, which overlap only partly after these exclusions.",
        "Paired-month intervals use the six May-October month pairs (2019 vs same month 2018) with a t interval on log ratios.",
        "Control destinations are mentioned in the same tourism subreddits; did_ratio = treated ratio / control ratio. Chernobyl has two control groups: Central European city breaks (cee: Krakow, Budapest, Prague, Warsaw) and other Ukrainian destinations (ukraine: Lviv, Odesa), the latter separating a Chernobyl-specific rise from a Ukraine-wide rise. Kyiv is reported separately as possible spillover because Chernobyl tours start in Kyiv. Split is not used because the word is ambiguous in English.",
        "Thread basis: threads with a mention / all threads active in the month.",
    ],
}
metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

pd.set_option("display.width", 250)
print(pd.DataFrame(dispersion_rows).query("pattern == 'main'").to_string(index=False))
print()
print(dest.to_string(index=False))
print()
print(pd.DataFrame(did_rows).to_string(index=False))
print()
print(local_counts.pivot(index="year_month", columns="subreddit", values="records").to_string())
