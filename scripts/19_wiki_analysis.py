import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import optimize, stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

RES = config.RESULTS_DIR
rng = np.random.default_rng(42)
LN2 = math.log(2)


def r4(v):
    return None if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))) else round(float(v), 4)


raw = pd.read_csv(config.EXTERNAL_DIR / config.WIKI_FILE, parse_dates=["date"])
wide = raw.pivot(index="date", columns="article", values="views").sort_index()
wide = wide.reindex(pd.date_range(wide.index.min(), wide.index.max(), freq="D"))

protected = set()
for ep in config.CHERNOBYL_EPISODES + config.GOT_S8_EPISODES:
    d = pd.Timestamp(ep)
    for k in range(-2, 4):
        protected.add(d + pd.Timedelta(days=k))
for item in config.WIKI_NEWS_DATES:
    a, b = (item, item) if isinstance(item, str) else item
    for d in pd.date_range(a, b):
        protected.add(d)

clean = wide.copy()
replaced = {}
for col in wide.columns:
    s = wide[col]
    med = s.rolling(15, center=True, min_periods=5).median()
    mask = (s > 5 * med) & ~s.index.isin(list(protected))
    clean.loc[mask, col] = med[mask]
    replaced[col] = int(mask.sum())

control = clean[list(config.WIKI_ARTICLES["control"])].sum(axis=1)


def baseline(series):
    b = {}
    for d in series.index[series.index.year == 2019]:
        if d.month == 2 and d.day == 29:
            continue
        vals = [series.get(pd.Timestamp(year=y, month=d.month, day=d.day)) for y in (2016, 2017, 2018)]
        vals = [v for v in vals if v is not None and not pd.isna(v)]
        b[d] = float(np.median(vals)) if len(vals) == 3 else np.nan
    return pd.Series(b)


base_c = baseline(control)


def ratio(article):
    s = clean[article]
    b = baseline(s)
    idx = b.index
    return (s.loc[idx] / b) / (control.loc[idx] / base_c.loc[idx])


W = (pd.Timestamp("2019-05-06"), pd.Timestamp("2019-06-09"))
out = {"replaced_days": replaced, "deviations": []}

R = {a: ratio(a) for a in ("Chernobyl_disaster", "Pripyat", "Chernobyl_Exclusion_Zone", "Valery_Legasov", "Lviv", "Kiev", "Odessa", "Dubrovnik", "Split,_Croatia", "Kotor")}
level = {a: r4(R[a].loc[W[0]:W[1]].median()) for a in R}
v = level["Chernobyl_disaster"]
out["H5_1"] = {"median_R_disaster": v, "verdict": "supported" if v >= 3 else ("refuted" if v < 1.5 else "partial"), "median_R_all": level}


def contrast(series, monday, after, before):
    a = series.loc[[monday + pd.Timedelta(days=k) for k in after]].mean()
    b = series.loc[[monday + pd.Timedelta(days=k) for k in before]].mean()
    return math.log(a / b)


def episode_test(article, episodes, after, before, drop_first=False, years_back=(1, 2, 3)):
    s = clean[article]
    eps = [pd.Timestamp(e) for e in episodes][1 if drop_first else 0:]
    d19 = [contrast(s, m, after, before) for m in eps]
    plc = []
    for m in eps:
        for k in years_back:
            mm = m - pd.Timedelta(days=364 * k)
            if mm.year >= 2016:
                plc.append(contrast(s, mm, after, before))
    t = stats.ttest_ind(d19, plc, equal_var=False, alternative="greater")
    diff = float(np.mean(d19) - np.mean(plc))
    va, vb = np.var(d19, ddof=1) / len(d19), np.var(plc, ddof=1) / len(plc)
    dfw = (va + vb) ** 2 / (va**2 / (len(d19) - 1) + vb**2 / (len(plc) - 1))
    se = math.sqrt(va + vb)
    q95 = stats.t.ppf(0.975, dfw)
    q90 = stats.t.ppf(0.95, dfw)
    return {
        "article": article,
        "contrasts_2019": [r4(x) for x in d19],
        "placebo_mean": r4(np.mean(plc)),
        "n_placebo": len(plc),
        "effect_log": r4(diff),
        "effect_pct": r4((math.exp(diff) - 1) * 100),
        "ci95": [r4((math.exp(diff - q95 * se) - 1) * 100), r4((math.exp(diff + q95 * se) - 1) * 100)],
        "ci90_log": [r4(diff - q90 * se), r4(diff + q90 * se)],
        "p_one_sided": r4(t.pvalue),
        "mann_whitney_p_one_sided": r4(stats.mannwhitneyu(d19, plc, alternative="greater").pvalue),
    }


ch_after, ch_before = (1, 2), (-4, -3, -2, -1)
out["H5_2"] = episode_test("Chernobyl_disaster", config.CHERNOBYL_EPISODES, ch_after, ch_before)
out["H5_2"]["note"] = "Primary preregistered test is the Welch t-test; mann_whitney_p_one_sided is a non-preregistered sensitivity check."
out["H5_2_without_first"] = episode_test("Chernobyl_disaster", config.CHERNOBYL_EPISODES, ch_after, ch_before, drop_first=True)
out["H5_2_other_articles"] = [episode_test(a, config.CHERNOBYL_EPISODES, ch_after, ch_before) for a in ("Pripyat", "Chernobyl_Exclusion_Zone")]

E = np.log(R["Chernobyl_disaster"]).rolling(7, center=True).mean()
peak = E.loc["2019-05-06":"2019-07-31"].idxmax()
seg = E.loc[peak:"2019-08-31"].dropna()
tt = np.arange(len(seg), dtype=float)


def model(t, a, tau):
    return a * np.exp(-t / tau)


def fit(y):
    p, _ = optimize.curve_fit(model, tt, y, p0=[y[0], 20], bounds=([0, 0.5], [50, 2000]))
    return p


a_hat, tau_hat = fit(seg.values)
resid = seg.values - model(tt, a_hat, tau_hat)
boots = []
for _ in range(1000):
    starts = rng.integers(0, len(resid) - 7 + 1, math.ceil(len(resid) / 7))
    rb = np.concatenate([resid[s : s + 7] for s in starts])[: len(resid)]
    try:
        boots.append(fit(model(tt, a_hat, tau_hat) + rb)[1] * LN2)
    except Exception:
        pass
late = float(E.loc["2019-08-25":"2019-08-31"].mean())
sens = {}
for end in ("2019-07-31", "2019-08-31", "2019-09-23", "2019-12-31"):
    sg = E.loc[peak:end].dropna()
    t2 = np.arange(len(sg), dtype=float)
    try:
        pp, _ = optimize.curve_fit(model, t2, sg.values, p0=[sg.values[0], 20], bounds=([0, 0.5], [50, 2000]))
        sens[end] = r4(pp[1] * LN2)
    except Exception:
        sens[end] = None
def model_plateau(t, a, tau, c):
    return a * np.exp(-t / tau) + c
try:
    pp, _ = optimize.curve_fit(model_plateau, tt, seg.values, p0=[seg.values[0], 20, 1], bounds=([0, 0.5, -5], [50, 2000, 10]))
    plateau = {"half_life_days": r4(pp[1] * LN2), "plateau_ratio": r4(math.exp(pp[2]))}
except Exception:
    plateau = None
Rm = R["Chernobyl_disaster"].rolling(7, center=True).mean()
peak_r = Rm.loc[peak]
after_peak = Rm.loc[peak:]
half_day = after_peak[after_peak <= peak_r / 2].index.min()
hl = tau_hat * LN2
out["H5_3"] = {
    "peak_date": str(peak.date()),
    "peak_excess_ratio": r4(math.exp(E.loc[peak])),
    "half_life_days": r4(hl),
    "half_life_ci95": [r4(np.percentile(boots, 2.5)), r4(np.percentile(boots, 97.5))],
    "mean_log_R_aug25_31": r4(late),
    "ratio_aug25_31": r4(math.exp(late)),
    "verdict": "supported" if 7 <= hl <= 60 and late > 0 else "refuted",
    "sensitivity_end_date_half_life": sens,
    "sensitivity_plateau_model": plateau,
    "days_until_excess_ratio_halves_raw_scale": None if pd.isna(half_day) else int((half_day - peak).days),
    "note": "Half-life is on the ln R scale; on the raw scale the ratio halves much faster. Bootstrap interval ignores model uncertainty and autocorrelation of the moving average, so it is too narrow; see sensitivity fields.",
}

win = R["Chernobyl_disaster"].loc[W[0]:W[1]].index
n = len(win)
diffs = []
for _ in range(2000):
    starts = rng.integers(0, n - 7 + 1, math.ceil(n / 7))
    idx = np.concatenate([np.arange(s, s + 7) for s in starts])[:n]
    d1 = R["Chernobyl_disaster"].loc[win].iloc[idx].median()
    d2 = R["Chernobyl_Exclusion_Zone"].loc[win].iloc[idx].median()
    diffs.append(math.log(d1) - math.log(d2))
point = math.log(level["Chernobyl_disaster"]) - math.log(level["Chernobyl_Exclusion_Zone"])
pz = []
for _ in range(2000):
    starts = rng.integers(0, n - 7 + 1, math.ceil(n / 7))
    idx = np.concatenate([np.arange(s0, s0 + 7) for s0 in starts])[:n]
    pz.append(math.log(R["Pripyat"].loc[win].iloc[idx].median()) - math.log(R["Chernobyl_Exclusion_Zone"].loc[win].iloc[idx].median()))
order = ["Chernobyl_disaster", "Pripyat", "Chernobyl_Exclusion_Zone"]
out["H5b"] = {
    "median_R": {a: level[a] for a in order},
    "valery_legasov_descriptive": level["Valery_Legasov"],
    "order_as_predicted": level["Chernobyl_disaster"] > level["Pripyat"] > level["Chernobyl_Exclusion_Zone"],
    "log_diff_disaster_vs_zone": r4(point),
    "ci95": [r4(np.percentile(diffs, 2.5)), r4(np.percentile(diffs, 97.5))],
    "verdict": "supported" if np.percentile(diffs, 2.5) > 0 else "refuted",
    "pripyat_vs_zone_log_diff_ci95": [r4(np.percentile(pz, 2.5)), r4(np.percentile(pz, 97.5))],
}
mini = clean["Chernobyl_(miniseries)"]
out["H5b_miniseries_descriptive"] = {"mean_views_2019_05_06_to_06_09": r4(mini.loc[W[0]:W[1]].mean()), "mean_views_2019_04": r4(mini.loc["2019-04"].mean())}
out["deviations"].append("H5c: 2016 placebo weeks coincide with real episodes of Game of Thrones season 6 (April-June 2016); a sensitivity without 2016 is reported.")
out["deviations"].append("H5.3: the first run used the unsmoothed ln R for the late-August mean; corrected to the preregistered 7-day smoothed E (1.615 vs 1.612, no change in verdict).")
out["deviations"].append("H6c: the preregistered threshold for March-April 2019 is applied to the mean of the two months; March and April are also reported separately.")
out["deviations"].append("Valery_Legasov failed the preregistered title check (2017 mean 24.2 views/day < 100): the title is correct but the article was rarely read before the series, so it is reported only descriptively and the H5b order uses three articles.")


def shift_reg(article, alpha):
    w = clean.loc["2019-04-08":"2019-06-03"]
    y = np.log(w[article] / control.loc[w.index])
    X = pd.DataFrame({"post": (w.index >= pd.Timestamp("2019-05-06")).astype(float), "trend": np.arange(len(w), dtype=float)}, index=w.index)
    X = X.join(pd.get_dummies(w.index.dayofweek, prefix="dow", drop_first=True).set_index(w.index).astype(float))
    X = sm.add_constant(X)
    m = sm.OLS(y.values, X.values).fit(cov_type="HAC", cov_kwds={"maxlags": 7})
    i = list(X.columns).index("post")
    b, se = float(m.params[i]), float(m.bse[i])
    z = stats.norm.ppf(1 - alpha / 2)
    return b, se, (b - z * se, b + z * se), float(1 - stats.norm.cdf(b / se))


b, se, ci, p = shift_reg("Chernobyl_disaster", 0.05)
out["H6a"] = {"article": "Chernobyl_disaster", "shift_log": r4(b), "shift_pct": r4((math.exp(b) - 1) * 100), "ci95_pct": [r4((math.exp(ci[0]) - 1) * 100), r4((math.exp(ci[1]) - 1) * 100)], "p_one_sided": r4(p), "meets_100pct_threshold": bool(b >= LN2)}
b, se, ci, p = shift_reg("Lviv", 0.10)
out["H6b"] = {"article": "Lviv", "shift_pct": r4((math.exp(b) - 1) * 100), "ci90_pct": [r4((math.exp(ci[0]) - 1) * 100), r4((math.exp(ci[1]) - 1) * 100)], "equivalent_within_15pct": bool(ci[0] >= math.log(0.85) and ci[1] <= math.log(1.15))}
desc = {}
for a in ("Kiev", "Odessa", "Pripyat", "Chernobyl_Exclusion_Zone"):
    b, se, ci, p = shift_reg(a, 0.05)
    desc[a] = {"shift_pct": r4((math.exp(b) - 1) * 100), "ci95_pct": [r4((math.exp(ci[0]) - 1) * 100), r4((math.exp(ci[1]) - 1) * 100)]}
out["H6_other_articles_descriptive"] = desc

monthly = clean.resample("MS").sum()
yoy = []
for m in pd.date_range("2018-09-01", "2019-10-01", freq="MS"):
    prev = m - pd.DateOffset(years=1)
    row = {"month": m.strftime("%Y-%m")}
    for a in ("Lviv", "Kiev", "Odessa", "Chernobyl_disaster", "Chernobyl_Exclusion_Zone"):
        row[a] = r4((monthly.loc[m, a] / monthly.loc[prev, a]) / (monthly.loc[m, "Kraków"] / monthly.loc[prev, "Kraków"]))
    yoy.append(row)
yoy = pd.DataFrame(yoy)
marapr = float(yoy[yoy.month.isin(["2019-03", "2019-04"])].Lviv.mean())
out["H6c"] = {"lviv_yoy_vs_krakow_mar_apr_2019": r4(marapr), "lviv_march": r4(float(yoy[yoy.month == "2019-03"].Lviv.iloc[0])), "lviv_april": r4(float(yoy[yoy.month == "2019-04"].Lviv.iloc[0])), "verdict": "supported" if marapr >= 1.2 else "not supported", "monthly": yoy.to_dict(orient="records")}

got_after, got_before = (1, 2), (-4, -3, -2, -1)
dub = episode_test("Dubrovnik", config.GOT_S8_EPISODES, got_after, got_before)
dub["equivalent_within_10pct"] = bool(dub["ci90_log"][0] >= math.log(0.9) and dub["ci90_log"][1] <= math.log(1.1))
dub["sensitivity_without_2016_placebo"] = episode_test("Dubrovnik", config.GOT_S8_EPISODES, got_after, got_before, years_back=(1, 2))
s8 = clean["Game_of_Thrones_(season_8)"]
s8c = [contrast(s8, pd.Timestamp(e), got_after, got_before) for e in config.GOT_S8_EPISODES]
out["H5c"] = {
    "dubrovnik": dub,
    "season8_mean_contrast_log": r4(np.mean(s8c)),
    "season8_effect_pct": r4((math.exp(np.mean(s8c)) - 1) * 100),
    "season8_at_least_30pct": bool(np.mean(s8c) >= math.log(1.3)),
    "controls_descriptive": [episode_test(a, config.GOT_S8_EPISODES, got_after, got_before) for a in ("Split,_Croatia", "Kotor")],
}

daily = pd.DataFrame({a: R[a] for a in R})
daily.index.name = "date"
daily.to_csv(RES / "wiki_ratio_2019_daily.csv")
yoy.to_csv(RES / "wiki_monthly_yoy_vs_krakow.csv", index=False)
metrics = json.loads(config.METRICS_FILE.read_text(encoding="utf-8")) if config.METRICS_FILE.exists() else {}
metrics["wiki"] = out
metrics["wiki"]["notes"] = [
    "Preregistered in docs/preregistration_h5_h8.md (commit 73256ca) before the data were downloaded.",
    "R(t) = (views / median of the same calendar day 2016-2018) / (same for Kraków+Prague+Budapest).",
    "Episode contrast: ln(mean of the two UTC days after an episode) - ln(mean of the four days before the episode day); placebo = same weekdays 52, 104, 156 weeks earlier.",
]
config.METRICS_FILE.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({k: v for k, v in out.items() if k not in ("H6c",)}, ensure_ascii=False, indent=1)[:6000])
print(yoy.to_string(index=False))
