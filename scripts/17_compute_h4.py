import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

RES = config.RESULTS_DIR
EXT = config.EXTERNAL_DIR
BASE = list(config.BASELINE_MONTHS)
POST = list(config.POST_PREMIERE_MONTHS)
PRE = list(config.PRE_PREMIERE_MONTHS)
rng = np.random.default_rng(42)


def r3(v):
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else round(float(v), 3)


def load_trends(path):
    d = pd.read_csv(path, skiprows=2)
    d.columns = ["week", "value"]
    d["value"] = pd.to_numeric(d.value.astype(str).str.replace("<1", "0.5", regex=False))
    d["week"] = pd.to_datetime(d.week)
    d["mid"] = d.week + pd.Timedelta(days=3)
    d["year_month"] = d.mid.dt.strftime("%Y-%m")
    return d


def block_boot_ratio(a, b, block, reps):
    a, b = np.asarray(a, float), np.asarray(b, float)
    def draw(x):
        n = len(x)
        starts = rng.integers(0, n - block + 1, math.ceil(n / block))
        return np.concatenate([x[s : s + block] for s in starts])[:n]
    vals = [draw(b).mean() / draw(a).mean() for _ in range(reps)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def months_of(d, months):
    return d[d.year_month.isin(months)]


trend_rows, trend_monthly = [], []
for name, rel in config.TRENDS_FILES.items():
    d = load_trends(EXT / rel)
    d = d[d.year_month.between("2018-01", "2019-12")]
    m = d.groupby("year_month").value.mean()
    for ym, v in m.items():
        trend_monthly.append({"query": name, "year_month": ym, "index": round(float(v), 3)})
    pre_tgt = list(config.DUBROVNIK_PRE_MONTHS) if config.TRENDS_CASE[name] == "dubrovnik" else PRE
    pre_ref = ["2018-" + m[5:] for m in pre_tgt]
    pairs = {"post_vs_baseline": (BASE, POST), "pre_vs_same_2018": (pre_ref, pre_tgt)}
    for contrast, (ref, tgt) in pairs.items():
        a, b = months_of(d, ref).value, months_of(d, tgt).value
        lo, hi = block_boot_ratio(a, b, config.H4_BLOCK_WEEKS, config.H4_BOOTSTRAP)
        trend_rows.append({"query": name, "contrast": contrast, "ref_mean": r3(a.mean()), "target_mean": r3(b.mean()), "ratio": r3(b.mean() / a.mean()), "ci_low": r3(lo), "ci_high": r3(hi), "weeks": f"{len(a)} vs {len(b)}"})
    peak = d.loc[d.value.idxmax()]
    trend_rows.append({"query": name, "contrast": "peak_week", "ref_mean": None, "target_mean": r3(peak.value), "ratio": None, "ci_low": None, "ci_high": None, "weeks": str(peak.week.date())})
trends = pd.DataFrame(trend_rows)
tmonthly = pd.DataFrame(trend_monthly)

dazv = pd.read_csv(EXT / config.DAZV_FILE)
dazv["year_month"] = dazv.year.astype(str) + "-" + dazv.month.astype(int).map("{:02d}".format)
dz = dazv.set_index("year_month").visitors


def sum_months(series, year, months):
    return float(sum(series.get(f"{year}-{m:02d}", np.nan) for m in months))


dazv_rows = []
for label, months in (("jan_apr", [1, 2, 3, 4]), ("mar_apr", [3, 4]), ("may_oct", list(range(5, 11))), ("jan_dec", list(range(1, 13)))):
    for y0, y1 in ((2017, 2018), (2018, 2019)):
        a, b = sum_months(dz, y0, months), sum_months(dz, y1, months)
        dazv_rows.append({"source": "dazv", "area": "chernobyl_zone", "period": label, "years": f"{y1}/{y0}", "ref": a, "target": b, "ratio": r3(b / a)})
def growth_break(series, y0, y1, pre_months, post_months):
    g = {m: series[f"{y1}-{m:02d}"] / series[f"{y0}-{m:02d}"] for m in pre_months + post_months}
    pre_l = np.array([math.log(g[m]) for m in pre_months])
    post_l = np.array([math.log(g[m]) for m in post_months])
    vp, vq = pre_l.var(ddof=1) / len(pre_l), post_l.var(ddof=1) / len(post_l)
    se = math.sqrt(vp + vq)
    dfw = (vp + vq) ** 2 / (vp**2 / (len(pre_l) - 1) + vq**2 / (len(post_l) - 1))
    q = stats.t.ppf((1 + config.CONFIDENCE_LEVEL) / 2, dfw)
    diff = post_l.mean() - pre_l.mean()
    return {
        "years": f"{y1}/{y0}",
        "pre_months": pre_months,
        "post_months": post_months,
        "monthly_growth": {f"{m:02d}": r3(v) for m, v in g.items()},
        "post_over_pre_growth": r3(math.exp(diff)),
        "ci_low": r3(math.exp(diff - q * se)),
        "ci_high": r3(math.exp(diff + q * se)),
        "welch_p": r3(stats.ttest_ind(post_l, pre_l, equal_var=False).pvalue),
        "log_diff": diff,
        "se": se,
    }


dazv_alt = pd.read_csv(EXT / config.DAZV_ALT_FILE)
dazv_alt["year_month"] = dazv_alt.year.astype(str) + "-" + dazv_alt.month.astype(int).map("{:02d}".format)
dz_alt = dazv_alt.set_index("year_month").visitors
breaks = {}
for label, series in (("main", dz), ("alt_chart", dz_alt)):
    for post_label, post_m in (("may_oct", list(range(5, 11))), ("jun_oct", list(range(6, 11)))):
        b19 = growth_break(series, 2018, 2019, [1, 2, 3, 4], post_m)
        b18 = growth_break(series, 2017, 2018, [1, 2, 3, 4], post_m)
        dd = b19["log_diff"] - b18["log_diff"]
        sd = math.sqrt(b19["se"] ** 2 + b18["se"] ** 2)
        q = stats.t.ppf((1 + config.CONFIDENCE_LEVEL) / 2, 8)
        for b in (b19, b18):
            b.pop("log_diff")
            b.pop("se")
        breaks[f"{label}_{post_label}"] = {
            "break_2019": b19,
            "placebo_2018": b18,
            "difference_of_breaks": r3(math.exp(dd)),
            "difference_ci_low": r3(math.exp(dd - q * sd)),
            "difference_ci_high": r3(math.exp(dd + q * sd)),
        }
dazv_break = {
    "data": "main = chart 2017-2019 (matches post text), alt_chart = chart 2017-2021",
    "results": breaks,
    "note": "post_over_pre_growth: average 2019/2018 monthly growth in the post months divided by that in January-April; the same for 2018/2017 is a placebo year without the series; difference_of_breaks compares the two. Intervals are t intervals over months (4 vs 6 or 5 points) and only rule out large changes.",
}

h1m = pd.read_csv(RES / "h1_monthly.csv")
reddit = h1m[(h1m.population == "tourism") & (h1m.pattern == "main")][["case", "year_month", "rate_authors_per_10k"]]
same_rows = []
for case, query in (("chernobyl", "chernobyl_tour"), ("dubrovnik", "dubrovnik")):
    r = reddit[reddit.case == case].set_index("year_month").rate_authors_per_10k
    tr = tmonthly[tmonthly["query"] == query].set_index("year_month")["index"]
    for b, p in zip(BASE, POST):
        row = {"case": case, "month": p[5:], "reddit_ratio": r3(r[p] / r[b]) if r[b] > 0 else None, "trends_ratio": r3(tr[p] / tr[b])}
        if case == "chernobyl":
            row["official_ratio"] = r3(dz[p] / dz[b])
        same_rows.append(row)
same = pd.DataFrame(same_rows)

corr_rows = []
for case, query in (("chernobyl", "chernobyl_tour"), ("dubrovnik", "dubrovnik"), ("dubrovnik", "dubrovnik_got")):
    r = reddit[reddit.case == case].set_index("year_month").rate_authors_per_10k
    tr = tmonthly[tmonthly["query"] == query].set_index("year_month")["index"]
    for label, months in (("all_14_months", BASE + PRE + POST), ("within_2018", BASE), ("within_2019", PRE + POST)):
        x, y = r.loc[months].to_numpy(), tr.loc[months].to_numpy()
        rho, p = stats.spearmanr(x, y)
        pr, pp = stats.pearsonr(x, y)
        corr_rows.append({"case": case, "query": query, "pair": "reddit_vs_trends", "window": label, "n_months": len(months), "spearman": r3(rho), "spearman_p": r3(p), "pearson": r3(pr), "pearson_p": r3(pp)})
    if case == "chernobyl" and query == "chernobyl_tour":
        for label, months in (("all_14_months", BASE + PRE + POST), ("within_2018", BASE), ("within_2019", PRE + POST)):
            off = dz.loc[months].to_numpy()
            for pair, x in (("reddit_vs_official", r.loc[months].to_numpy()), ("trends_vs_official", tr.loc[months].to_numpy())):
                rho, p = stats.spearmanr(x, off)
                corr_rows.append({"case": case, "query": query, "pair": pair, "window": label, "n_months": len(months), "spearman": r3(rho), "spearman_p": r3(p), "pearson": None, "pearson_p": None})
corr = pd.DataFrame(corr_rows)

dzs = {}
for key in ("croatia_monthly", "county_monthly", "cities_monthly", "cities_annual"):
    f = EXT / "official" / f"dzs_{key}.csv"
    if f.exists():
        dzs[key] = pd.read_csv(f)
official_rows = []
if "croatia_monthly" in dzs and "county_monthly" in dzs:
    for key, frame in (("croatia", dzs["croatia_monthly"]), ("county", dzs["county_monthly"])):
        frame = frame.copy()
        frame["year_month"] = frame.year_month.astype(str)
        for area, g in frame.groupby("area"):
            g = g.set_index("year_month")
            for metric in ("arrivals", "nights"):
                if metric not in g:
                    continue
                for label, ref, tgt in (("may_oct", BASE, POST), ("march", ["2018-03"], ["2019-03"]), ("april", ["2018-04"], ["2019-04"])):
                    if set(ref + tgt) <= set(g.index):
                        a, b = float(g.loc[ref, metric].sum()), float(g.loc[tgt, metric].sum())
                        official_rows.append({"source": f"dzs_{key}", "area": area, "metric": metric, "period": label, "years": "2019/2018", "ref": a, "target": b, "ratio": r3(b / a)})
relative = {}
if "croatia_monthly" in dzs and "county_monthly" in dzs:
    hr = dzs["croatia_monthly"].set_index("year_month")
    cty = dzs["county_monthly"].set_index("year_month")
    for metric in ("arrivals", "nights"):
        for y0, y1 in ((2017, 2018), (2018, 2019)):
            rel = {}
            for m in range(1, 13):
                a, b = f"{y0}-{m:02d}", f"{y1}-{m:02d}"
                rel[m] = (cty.loc[b, metric] / cty.loc[a, metric]) / (hr.loc[b, metric] / hr.loc[a, metric])
            pre_l = [math.log(rel[m]) for m in (1, 2, 3)]
            post_l = [math.log(rel[m]) for m in range(5, 11)]
            def summary(vals):
                v = np.array(vals)
                q = stats.t.ppf((1 + config.CONFIDENCE_LEVEL) / 2, len(v) - 1)
                s_ = v.std(ddof=1) / math.sqrt(len(v))
                return r3(math.exp(v.mean())), r3(math.exp(v.mean() - q * s_)), r3(math.exp(v.mean() + q * s_))
            relative[f"{metric}_{y1}_vs_{y0}"] = {
                "monthly_relative_growth": {f"{m:02d}": r3(v) for m, v in rel.items()},
                "jan_mar": summary(pre_l),
                "may_oct": summary(post_l),
                "april": r3(rel[4]),
                "note": "County growth divided by Croatia growth for the same month; 1 means Dubrovnik-Neretva grew like Croatia. Values: mean ratio and 95% t interval over months.",
            }
city_rows = []
if "cities_annual" in dzs:
    ca = dzs["cities_annual"]
    for metric in ("arrivals", "nights"):
        for y in sorted(ca.year.unique()):
            g = ca[ca.year == y].set_index("area")
            col = f"{metric}_index_prev"
            if col not in g or "Dubrovnik" not in g.index:
                continue
            ctrl = [c for c in config.H4_DUBROVNIK_CONTROL_CITIES if c in g.index]
            dub = g.loc["Dubrovnik", col]
            ctrl_vals = g.loc[ctrl, col].astype(float)
            split = g.loc["Split", col] if "Split" in g.index else float("nan")
            zadar = g.loc["Zadar", col] if "Zadar" in g.index else float("nan")
            city_rows.append({"metric": metric, "year": int(y), "dubrovnik_index": r3(dub), "controls_mean_index": r3(ctrl_vals.mean()), "controls_min": r3(ctrl_vals.min()), "controls_max": r3(ctrl_vals.max()), "controls": ",".join(ctrl), "dubrovnik_minus_controls_pp": r3(dub - ctrl_vals.mean()), "split_index": r3(split), "zadar_index": r3(zadar), "dubrovnik_minus_split_pp": r3(dub - split)})
official = pd.DataFrame(dazv_rows + official_rows)
cities = pd.DataFrame(city_rows)

trends.to_csv(RES / "h4_trends.csv", index=False)
tmonthly.to_csv(RES / "h4_trends_monthly.csv", index=False)
same.to_csv(RES / "h4_same_month_ratios.csv", index=False)
corr.to_csv(RES / "h4_correlations.csv", index=False)
official.to_csv(RES / "h4_official.csv", index=False)
cities.to_csv(RES / "h4_cities.csv", index=False)

metrics = json.loads(config.METRICS_FILE.read_text(encoding="utf-8")) if config.METRICS_FILE.exists() else {}
metrics["h4"] = {
    "trends": trends.to_dict(orient="records"),
    "same_month_ratios": same.to_dict(orient="records"),
    "correlations": corr.to_dict(orient="records"),
    "official": official.to_dict(orient="records"),
    "dazv_growth_break": dazv_break,
    "cities_annual": cities.to_dict(orient="records"),
    "dubrovnik_county_vs_croatia": relative,
    "dzs_files_loaded": sorted(dzs),
    "notes": [
        "Google Trends: one download per query for 2018-01-01..2019-12-31 worldwide, weekly, no stitching; each series has its own 0-100 scale, so only within-query ratios are compared.",
        "Trends ratios: mean weekly index in May-October 2019 / May-October 2018 (weeks assigned to months by mid-week date); 95% intervals from a moving-block bootstrap (4-week blocks).",
        "Official Chernobyl data: monthly visitors to the exclusion zone published by the State Agency for Exclusion Zone Management (DAZV); 2017-01..2019-10 from the 2017-2019 chart attached to the post (Jan-Oct 2019 = 107,641), later months from the 2017-2021 chart; the 2017-2021 chart has lower 2018-2019 values and is used as a robustness check. See official/dazv_source.txt.",
        "Alternative explanations for Chernobyl growth named by the reviewer: electronic tickets introduced in test mode on 2018-09-12 (government announcement) and the presidential decree on developing the zone in July 2019. For Dubrovnik: off-season growth already in January-March 2019 (before season 8) and again in November 2019, Easter on 1 April 2018 vs 21 April 2019, strong growth of Dubrovnik airport traffic in early 2019, an international summit in Dubrovnik in April 2019.",
        "Control towns for Dubrovnik are mostly in Istria (car tourism, different source markets); Split, the closest comparable airport-and-cruise destination and also a Game of Thrones location, is reported separately. Annual town data cannot separate seasons.",
        "Croatian data: DZS commercial accommodation, monthly for Croatia (table 1.1) and Dubrovnik-Neretva county (1.2) 2017-2019, annual for towns 2017-2019 (reports SI-1616, SI-1639 and PX BS_T01/BS_TU16); see official/dzs_sources.txt. Town indices are computed from raw counts.",
        "Pre periods differ by source because the data differ: Reddit has no January-February; Trends pre = March-April for Chernobyl and March only for Dubrovnik (season 8 started 14 April); DAZV pre = January-April (premiere in May); DZS county pre = January-March.",
        "Trends intervals describe variability within the window only; each query is a single Google sample.",
        "Correlations are descriptive: monthly series are autocorrelated and share one 2019 shock, so p-values are optimistic; within-year windows show whether co-movement exists outside the event.",
    ],
}
config.METRICS_FILE.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

pd.set_option("display.width", 250)
print(trends.to_string(index=False))
print(pd.DataFrame(dazv_rows).to_string(index=False))
print(json.dumps(dazv_break, ensure_ascii=False))
print(same.to_string(index=False))
print(corr.to_string(index=False))
print(pd.DataFrame(official_rows).to_string(index=False) if official_rows else "no dzs monthly yet")
print(cities.to_string(index=False) if len(cities) else "no dzs cities yet")
print(json.dumps(relative, ensure_ascii=False, indent=1))
