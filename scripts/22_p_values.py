import json
import math
import sys
from pathlib import Path

import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

RES = config.RESULTS_DIR
LEVEL = config.CONFIDENCE_LEVEL
H1_DF = 2 * (len(config.BASELINE_MONTHS) - 1)


def from_log_ci(est, low, high, df=None):
    q = stats.t.ppf((1 + LEVEL) / 2, df) if df else stats.norm.ppf((1 + LEVEL) / 2)
    se = (math.log(high) - math.log(low)) / (2 * q)
    stat = math.log(est) / se
    p = 2 * (stats.t.sf(abs(stat), df) if df else stats.norm.sf(abs(stat)))
    return round(stat, 3), p


rows = []


def add(hypothesis, name, est, low, high, method, df=None):
    stat, p = from_log_ci(est, low, high, df)
    rows.append({"hypothesis": hypothesis, "estimate": name, "ratio": est, "ci_low": low, "ci_high": high, "statistic": stat, "p_two_sided": round(p, 4), "method": method})


dest = pd.read_csv(RES / "h1_robust_destinations.csv")
dest = dest[dest.basis == "authors"].set_index("flag")
for flag, label in (("chernobyl_main", "mentions_chernobyl_post_vs_baseline"), ("dubrovnik_main", "mentions_dubrovnik_post_vs_baseline")):
    r = dest.loc[flag]
    add("H1", label, r.ratio, r.ci_adjusted_low, r.ci_adjusted_high, f"log ratio, phi-adjusted, t df={H1_DF}", H1_DF)
r = dest.loc["chernobyl_main"]
add("H1", "mentions_chernobyl_pre_vs_baseline", r.pre_vs_baseline_ratio, r.pre_vs_baseline_adj_low, r.pre_vs_baseline_adj_high, f"log ratio, phi-adjusted, t df={H1_DF}", H1_DF)
add("H1", "mentions_chernobyl_post_vs_pre", r.post_vs_pre_ratio, r.post_vs_pre_adj_low, r.post_vs_pre_adj_high, f"log ratio, phi-adjusted, t df={H1_DF}", H1_DF)

did = pd.read_csv(RES / "h1_robust_did.csv")
did = did[did.basis == "authors"].set_index("control_group")
for group in ("cee", "ukraine", "adriatic"):
    r = did.loc[group]
    add("H1", f"did_{r.case}_vs_{group}", r.did_ratio, r.did_ci_adjusted_low, r.did_ci_adjusted_high, f"log DiD ratio, phi-adjusted, t df={H1_DF}", H1_DF)

trends = pd.read_csv(RES / "h4_trends.csv")
trends = trends[trends.contrast == "post_vs_baseline"]
for _, r in trends.iterrows():
    add("H1", f"trends_{r['query']}_post_vs_baseline", r.ratio, r.ci_low, r.ci_high, "normal approximation from block-bootstrap interval, log scale")

coh = pd.read_csv(RES / "h2_cohorts.csv")
coh = coh[(coh.horizon_days == config.PRIMARY_HORIZON_DAYS) & (coh.outcome == "tourism_any")]
for cohort, control, version in (
    ("chernobyl_show", "control_may", "B_new_authors"),
    ("chernobyl_place", "control_may", "B_new_authors"),
    ("got", "control_apr", "B_new_authors"),
    ("sopranos", "control_may", "B_new_authors"),
    ("chernobyl_show", "sopranos", "B_new_authors"),
    ("chernobyl_show", "control_may", "A_all_authors"),
    ("sopranos", "control_may", "A_all_authors"),
):
    r = coh[(coh.cohort == cohort) & (coh.control == control) & (coh.version == version)].iloc[0]
    add("H3", f"transition_{cohort}_vs_{control}_{version}", r.rr_mh, r.rr_mh_low, r.rr_mh_high, "Mantel-Haenszel RR, Greenland-Robins variance, normal")

metrics = json.loads(config.METRICS_FILE.read_text(encoding="utf-8"))
county = metrics["h4"]["dubrovnik_county_vs_croatia"]["arrivals_2019_vs_2018"]
for label, months in (("may_oct", ("05", "06", "07", "08", "09", "10")), ("jan_mar", ("01", "02", "03"))):
    values = [county["monthly_relative_growth"][m] for m in months]
    t = stats.ttest_1samp(values, 1.0)
    mean, low, high = county[label]
    rows.append({"hypothesis": "H4", "estimate": f"dubrovnik_county_vs_croatia_{label}", "ratio": mean, "ci_low": low, "ci_high": high, "statistic": round(float(t.statistic), 3), "p_two_sided": round(float(t.pvalue), 4), "method": f"one-sample t-test of monthly relative growth against 1, df={len(values) - 1}"})

out = pd.DataFrame(rows)
out.to_csv(RES / "p_values.csv", index=False)
metrics["p_values"] = {
    "rows": out.where(out.notna(), None).to_dict(orient="records"),
    "note": "Two-sided p-values for estimates whose scripts report only intervals. Derived from the reported interval on the log scale with the same quantile that built it; the DZS rows are computed directly from monthly values. Welch, Fisher and Wikipedia p-values are reported by their own scripts.",
}
config.METRICS_FILE.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
print(out.to_string(index=False))
