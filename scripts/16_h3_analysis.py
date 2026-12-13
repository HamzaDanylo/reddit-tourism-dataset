import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

Z = stats.norm.ppf((1 + config.CONFIDENCE_LEVEL) / 2)
LABELS = list(config.H3_LABELS)
TOUR = set(config.H3_TOURISM_LABELS)
RES = config.RESULTS_DIR
LAB = config.REPO_ROOT / "labeling"


def read_any(path):
    head = Path(path).read_text(encoding="utf-8-sig").splitlines()[0]
    sep = ";" if head.count(";") > head.count(",") else ","
    return pd.read_csv(path, sep=sep, encoding="utf-8-sig", dtype={"sample_id": int})


def norm(frame, suffix):
    f = frame[["sample_id", "case", "is_place_mention", "intent"]].copy()
    f["is_place_mention"] = pd.to_numeric(f.is_place_mention).astype(int)
    f["intent"] = f.intent.astype(str).str.strip()
    f.loc[f.is_place_mention == 0, "intent"] = "unrelated"
    f["tourism"] = f.intent.isin(TOUR).astype(int)
    return f.rename(columns={c: f"{c}_{suffix}" for c in ("is_place_mention", "intent", "tourism")})


def kappa(a, b, cats):
    t = pd.crosstab(pd.Categorical(a, categories=cats), pd.Categorical(b, categories=cats), dropna=False).to_numpy()
    n = t.sum()
    po = np.trace(t) / n
    pe = (t.sum(0) * t.sum(1)).sum() / n**2
    degenerate = (t.sum(0) > 0).sum() < 2 or (t.sum(1) > 0).sum() < 2
    return (float("nan") if degenerate or pe >= 1 else (po - pe) / (1 - pe)), po


def boot_kappa(a, b, cats, reps=2000, seed=42):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    vals = []
    for _ in range(reps):
        i = rng.integers(0, len(a), len(a))
        k, _ = kappa(a[i], b[i], cats)
        if not np.isnan(k):
            vals.append(k)
    if len(vals) < reps * 0.9:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def binary_scores(truth, pred):
    truth, pred = np.asarray(truth), np.asarray(pred)
    tp = int(((truth == 1) & (pred == 1)).sum())
    fp = int(((truth == 0) & (pred == 1)).sum())
    fn = int(((truth == 1) & (pred == 0)).sum())
    tn = int(((truth == 0) & (pred == 0)).sum())
    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    prec = tp / (tp + fp) if tp + fp else float("nan")
    f1 = 2 * prec * sens / (prec + sens) if prec + sens else float("nan")
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "sensitivity": sens, "specificity": spec, "precision": prec, "f1": f1}


def macro_f1(truth, pred, cats):
    out = []
    for c in cats:
        s = binary_scores((np.asarray(truth) == c).astype(int), (np.asarray(pred) == c).astype(int))
        if s["tp"] + s["fn"] > 0:
            out.append(0 if math.isnan(s["f1"]) else s["f1"])
    return float(np.mean(out)) if out else float("nan")


def wilson(x, n):
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = x / n
    d = 1 + Z**2 / n
    c = (p + Z**2 / (2 * n)) / d
    h = Z * math.sqrt(p * (1 - p) / n + Z**2 / (4 * n**2)) / d
    return p, c - h, c + h


def newcombe(x1, n1, x0, n0):
    p1, l1, u1 = wilson(x1, n1)
    p0, l0, u0 = wilson(x0, n0)
    d = p1 - p0
    return d, d - math.sqrt((p1 - l1) ** 2 + (u0 - p0) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p0 - l0) ** 2)


def r3(v):
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else round(float(v), 3)


mentions = pd.read_csv(RES / "h3_mentions.csv", dtype={"id": str})
labels = pd.DataFrame([json.loads(l) for l in (RES / "h3_llm_labels.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()])
data = mentions.merge(labels, on="uid", how="left")
assert data.intent.notna().all()
data.loc[data.is_place_mention == 0, "intent"] = "unrelated"
data["tourism"] = data.intent.isin(TOUR).astype(int)


def period_of(row):
    m = row.year_month
    if m in config.BASELINE_MONTHS:
        return "baseline"
    if m in config.POST_PREMIERE_MONTHS:
        return "post"
    if row.case == "dubrovnik" and m not in config.DUBROVNIK_PRE_MONTHS:
        return "after_got_s8_start"
    return "pre"


data["period"] = data.apply(period_of, axis=1)

key = pd.read_csv(LAB / "h3_gold_key.csv", dtype={"id": str})
key["uid"] = key.case + ":" + key.id
gold = norm(read_any(LAB / "h3_gold_rater_a.csv"), "a").merge(norm(read_any(LAB / "h3_gold_rater_b.csv"), "b"), on=["sample_id", "case"])
gold = gold.merge(key[["sample_id", "uid", "period"]], on="sample_id").merge(
    data[["uid", "is_place_mention", "intent", "tourism"]].rename(columns={"is_place_mention": "is_place_mention_m", "intent": "intent_m", "tourism": "tourism_m"}),
    on="uid",
)
assert len(gold) == len(key)

val_rows = []
schemes = {"tourism_binary": ("tourism", [0, 1]), "intent_5": ("intent", LABELS), "is_place_mention": ("is_place_mention", [0, 1])}
refs = {
    "rater_a": lambda g, col: (g, g[f"{col}_a"]),
    "rater_b": lambda g, col: (g, g[f"{col}_b"]),
    "raters_agree": lambda g, col: (g[g[f"{col}_a"] == g[f"{col}_b"]], g[g[f"{col}_a"] == g[f"{col}_b"]][f"{col}_a"]),
}
groups = {"all": gold}
for case in ("chernobyl", "dubrovnik"):
    groups[case] = gold[gold.case == case]
for per in ("baseline", "post"):
    groups[f"period_{per}"] = gold[gold.period == per]
for scheme, (col, cats) in schemes.items():
    for ref_name, pick in refs.items():
        for gname, g in groups.items():
            sub, truth = pick(g, col)
            if len(sub) < 5:
                continue
            pred = sub[f"{col}_m"]
            k, acc = kappa(truth, pred, cats)
            lo, hi = boot_kappa(truth.to_numpy(), pred.to_numpy(), cats)
            row = {"scheme": scheme, "reference": ref_name, "group": gname, "n": len(sub), "accuracy": r3(acc), "kappa": r3(k), "kappa_low": r3(lo), "kappa_high": r3(hi), "macro_f1": r3(macro_f1(truth, pred, cats))}
            if scheme != "intent_5":
                row.update({k2: (r3(v) if isinstance(v, float) else v) for k2, v in binary_scores(truth, pred).items()})
            val_rows.append(row)
validation = pd.DataFrame(val_rows)
validation.to_csv(RES / "h3_validation.csv", index=False)

agreed = gold[gold.intent_a == gold.intent_b]
conf = pd.crosstab(pd.Categorical(agreed.intent_a, categories=LABELS), pd.Categorical(agreed.intent_m, categories=LABELS), dropna=False)
conf.index.name, conf.columns.name = "human_agreed", "model"
conf.to_csv(RES / "h3_confusion_agreed_vs_model.csv")
errors = gold[(gold.tourism_a == gold.tourism_b) & (gold.tourism_m != gold.tourism_a)][["sample_id", "uid", "case", "period", "intent_a", "intent_b", "intent_m"]]
errors.merge(data[["uid", "thread_title", "full_text"]], on="uid").to_csv(LAB / "h3_model_errors.csv", index=False)

bin_agreed = gold[gold.tourism_a == gold.tourism_b]
cal = binary_scores(bin_agreed.tourism_a, bin_agreed.tourism_m)

cell_rows = []
for ref in ("a", "b"):
    for (case, per), g in gold.groupby(["case", "period"]):
        sc = binary_scores(g[f"tourism_{ref}"], g.tourism_m)
        _, slo, shi = wilson(sc["tp"], sc["tp"] + sc["fn"]) if sc["tp"] + sc["fn"] else (0, float("nan"), float("nan"))
        _, plo, phi_ = wilson(sc["tn"], sc["tn"] + sc["fp"]) if sc["tn"] + sc["fp"] else (0, float("nan"), float("nan"))
        cell_rows.append({"reference": f"rater_{ref}", "case": case, "period": per, "n": len(g), **{k: (r3(v) if isinstance(v, float) else v) for k, v in sc.items()}, "sensitivity_low": r3(slo), "sensitivity_high": r3(shi), "specificity_low": r3(plo), "specificity_high": r3(phi_)})
cells = pd.DataFrame(cell_rows)

gold_est_rows = []
for ref in ("a", "b"):
    per_est = {}
    for case in ("chernobyl", "dubrovnik"):
        for per in ("baseline", "post"):
            full = data[(data.case == case) & (data.period == per)]
            g = gold[(gold.case == case) & (gold.period == per)]
            n_cell, n_gold = len(full), len(g)
            model_share = full.tourism.mean()
            diff = (g[f"tourism_{ref}"] - g.tourism_m).to_numpy(float)
            est = model_share + diff.mean()
            var = diff.var(ddof=1) / n_gold * (1 - n_gold / n_cell)
            per_est[(case, per)] = (est, var)
            gold_est_rows.append({"reference": f"rater_{ref}", "case": case, "period": per, "cell_size": n_cell, "gold_n": n_gold, "model_share": r3(model_share), "correction": r3(diff.mean()), "estimate": r3(est), "ci_low": r3(est - Z * math.sqrt(var)), "ci_high": r3(est + Z * math.sqrt(var))})
        (e0, v0), (e1, v1) = per_est[(case, "baseline")], per_est[(case, "post")]
        d = e1 - e0
        sd = math.sqrt(v0 + v1)
        gold_est_rows.append({"reference": f"rater_{ref}", "case": case, "period": "post_minus_baseline", "cell_size": None, "gold_n": None, "model_share": None, "correction": None, "estimate": r3(d), "ci_low": r3(d - Z * sd), "ci_high": r3(d + Z * sd)})
gold_estimates = pd.DataFrame(gold_est_rows)


def cluster_boot_diff(case, reps=2000, seed=42):
    r = np.random.default_rng(seed)
    out = []
    cells_ = {}
    for per in ("baseline", "post"):
        g = data[(data.case == case) & (data.period == per)]
        agg = g.groupby("author").agg(x=("tourism", "sum"), n=("tourism", "size"))
        cells_[per] = (agg.x.to_numpy(), agg.n.to_numpy())
    for _ in range(reps):
        vals = []
        for per in ("baseline", "post"):
            x, n = cells_[per]
            i = r.integers(0, len(x), len(x))
            vals.append(x[i].sum() / n[i].sum())
        out.append(vals[1] - vals[0])
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


cluster_rows = []
for case in ("chernobyl", "dubrovnik"):
    lo, hi = cluster_boot_diff(case)
    cluster_rows.append({"case": case, "share_diff_cluster_low": r3(lo), "share_diff_cluster_high": r3(hi)})
cluster = pd.DataFrame(cluster_rows)

monthly = pd.read_csv(RES / "h1_monthly.csv")
active = monthly[(monthly.population == "tourism") & (monthly.pattern == "main")][["case", "year_month", "active_authors", "records"]]

est_rows = []
for case in ("chernobyl", "dubrovnik"):
    d = data[data.case == case]
    base = d[d.period == "baseline"]
    for per in ("baseline", "pre", "after_got_s8_start", "post"):
        g = d[d.period == per]
        if g.empty:
            continue
        x, n = int(g.tourism.sum()), len(g)
        p, lo, hi = wilson(x, n)
        sens, spec = cal["sensitivity"], cal["specificity"]
        corrected = (p + spec - 1) / (sens + spec - 1) if sens + spec - 1 > 0 else float("nan")
        row = {
            "case": case,
            "period": per,
            "months": ",".join(sorted(g.year_month.unique())),
            "mentions": n,
            "tourism_mentions": x,
            "tourism_share": r3(p),
            "tourism_share_low": r3(lo),
            "tourism_share_high": r3(hi),
            "tourism_share_corrected": r3(min(1, max(0, corrected))),
            "place_share": r3(g.is_place_mention.mean()),
        }
        for lab in LABELS:
            row[f"share_{lab}"] = r3((g.intent == lab).mean())
        if per != "baseline":
            dd, dlo, dhi = newcombe(x, n, int(base.tourism.sum()), len(base))
            row.update({"share_diff_vs_baseline": r3(dd), "share_diff_low": r3(dlo), "share_diff_high": r3(dhi)})
            tab = [[x, n - x], [int(base.tourism.sum()), len(base) - int(base.tourism.sum())]]
            row["fisher_p_vs_baseline"] = r3(stats.fisher_exact(tab)[1])
        est_rows.append(row)
estimates = pd.DataFrame(est_rows)


def rate_contrast(case, flag_col):
    d = data[(data.case == case) & (data[flag_col] == 1)]
    per_month = d.groupby("year_month").author.nunique().rename("x")
    a = active[active.case == case].set_index("year_month").join(per_month).fillna({"x": 0})
    out = {}
    def block(months):
        return int(a.loc[months, "x"].sum()), int(a.loc[months, "active_authors"].sum())
    xb, nb = block(list(config.BASELINE_MONTHS))
    xp, np_ = block(list(config.POST_PREMIERE_MONTHS))
    chi, df = 0.0, 0
    for months in (list(config.BASELINE_MONTHS), list(config.POST_PREMIERE_MONTHS)):
        xs, ns = a.loc[months, "x"].to_numpy(float), a.loc[months, "active_authors"].to_numpy(float)
        pr = xs.sum() / ns.sum()
        if pr > 0:
            chi += float(((xs - ns * pr) ** 2 / (ns * pr * (1 - pr))).sum())
            df += len(xs) - 1
    phi = chi / df if df else float("nan")
    rr = (xp / np_) / (xb / nb) if xb and xp else float("nan")
    se = math.sqrt(1 / xb - 1 / nb + 1 / xp - 1 / np_) if xb and xp else float("nan")
    tq = stats.t.ppf((1 + config.CONFIDENCE_LEVEL) / 2, df) if df else Z
    sc = math.sqrt(max(1.0, phi))
    pairs = [(b, p) for b, p in zip(config.BASELINE_MONTHS, config.POST_PREMIERE_MONTHS)]
    logs = []
    for b, p in pairs:
        rb = a.loc[b, "x"] / a.loc[b, "active_authors"]
        rp = a.loc[p, "x"] / a.loc[p, "active_authors"]
        if rb > 0 and rp > 0:
            logs.append(math.log(rp / rb))
    logs = np.array(logs)
    tp = stats.t.ppf((1 + config.CONFIDENCE_LEVEL) / 2, len(logs) - 1)
    m, s = logs.mean(), logs.std(ddof=1) / math.sqrt(len(logs))
    out.update(
        {
            "case": case,
            "measure": flag_col,
            "baseline_author_months": xb,
            "post_author_months": xp,
            "rate_baseline_per_10k": r3(xb / nb * config.PER_UNITS),
            "rate_post_per_10k": r3(xp / np_ * config.PER_UNITS),
            "ratio": r3(rr),
            "ci_adjusted_low": r3(rr * math.exp(-tq * se * sc)),
            "ci_adjusted_high": r3(rr * math.exp(tq * se * sc)),
            "phi": r3(phi),
            "paired_month_ratio": r3(math.exp(m)),
            "paired_month_low": r3(math.exp(m - tp * s)),
            "paired_month_high": r3(math.exp(m + tp * s)),
        }
    )
    return out


data["any_mention"] = 1
rate_rows = [rate_contrast(c, f) for c in ("chernobyl", "dubrovnik") for f in ("any_mention", "is_place_mention", "tourism")]
rates = pd.DataFrame(rate_rows)

estimates = estimates.merge(cluster.assign(period="post"), on=["case", "period"], how="left")
estimates.to_csv(RES / "h3_estimates.csv", index=False)
gold_estimates.to_csv(RES / "h3_gold_based_estimates.csv", index=False)
cells.to_csv(RES / "h3_validation_cells.csv", index=False)
rates.to_csv(RES / "h3_rates.csv", index=False)
data[["uid", "case", "subreddit", "content_type", "year_month", "period", "author", "model", "is_place_mention", "intent", "tourism"]].to_csv(RES / "h3_llm_labels_full.csv", index=False)

metrics = json.loads(config.METRICS_FILE.read_text(encoding="utf-8")) if config.METRICS_FILE.exists() else {}
h3 = metrics.setdefault("h3", {})
h3["validation"] = validation.to_dict(orient="records")
h3["confusion_agreed_vs_model"] = conf.to_dict()
h3["calibration_binary_agreed"] = {k: (r3(v) if isinstance(v, float) else v) for k, v in cal.items()}
h3["estimates"] = estimates.to_dict(orient="records")
h3["gold_based_estimates"] = gold_estimates.to_dict(orient="records")
h3["validation_cells"] = cells.to_dict(orient="records")
h3["rates"] = rates.to_dict(orient="records")
h3["model"] = sorted(labels.model.unique().tolist())
h3["notes"] = [
    "All tourism-subreddit mentions (travel, solotravel, roadtrip; no bots) in May-Oct 2018, Mar-Apr 2019 and May-Oct 2019 were classified by the LLM with the prompt following labeling/RULES.md; input = thread title + first 1200 characters, period hidden.",
    "Validation: 130 records labelled independently by two people; the model is compared with each rater and with records where both raters agree.",
    "Primary scheme: binary tourism (already_visited, logistics_question, planning_to_visit, travel_advice) vs unrelated.",
    "Primary estimate of the tourism share per case and period: model share over all mentions plus the mean human-minus-model difference in the gold records of that cell (difference estimator with finite population correction), separately for each rater; the gold sample is a probability sample within each case x period cell.",
    "tourism_share_corrected (Rogan-Gladen with pooled sensitivity and specificity from records where raters agree) is illustrative only: specificity rests on 19 negatives and differs by period.",
    "Raw share differences use Newcombe intervals treating mentions as independent; share_diff_cluster_* resample authors instead.",
    "Model errors: sensitivity about 0.99, specificity 0.25-0.5; the model tends to label news and series talk as tourism, so raw shares are inflated.",
    "Rates: author-months with at least one mention of the given kind per 10,000 active authors in tourism subreddits; intervals widened by sqrt(phi) with t quantile, plus paired-month intervals.",
    "The any_mention row in rates repeats the primary H1 estimate and is not separate evidence; the tourism row uses raw model labels whose specificity is low and varies by cell, so it can be biased.",
    "Dubrovnik April 2019 follows the start of Game of Thrones season 8 and is reported separately.",
]
config.METRICS_FILE.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

pd.set_option("display.width", 250)
v = validation[(validation.group == "all")]
print(v[["scheme", "reference", "n", "accuracy", "kappa", "kappa_low", "kappa_high", "macro_f1", "sensitivity", "specificity"]].to_string(index=False))
print(validation[(validation.scheme == "tourism_binary") & (validation.reference == "raters_agree")][["group", "n", "accuracy", "kappa", "sensitivity", "specificity"]].to_string(index=False))
print(conf.to_string())
print(estimates[["case", "period", "mentions", "tourism_mentions", "tourism_share", "tourism_share_low", "tourism_share_high", "tourism_share_corrected", "place_share", "share_diff_vs_baseline", "share_diff_low", "share_diff_high", "fisher_p_vs_baseline"]].to_string(index=False))
print(rates.to_string(index=False))
print("errors where raters agree:", len(errors))
print(gold_estimates.to_string(index=False))
print(cluster.to_string(index=False))
print(cells.to_string(index=False))
