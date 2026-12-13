import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

LABELS = ["already_visited", "logistics_question", "planning_to_visit", "travel_advice", "unrelated"]
TOURISM = {"already_visited", "logistics_question", "planning_to_visit", "travel_advice"}


def read_any(path):
    head = Path(path).read_text(encoding="utf-8-sig").splitlines()[0]
    sep = ";" if head.count(";") > head.count(",") else ","
    return pd.read_csv(path, sep=sep, encoding="utf-8-sig")


def clean(frame):
    out = frame[["sample_id", "case", "is_place_mention", "intent"]].copy()
    out["is_place_mention"] = pd.to_numeric(out.is_place_mention).astype(int)
    out["intent"] = out.intent.astype(str).str.strip()
    out.loc[out.is_place_mention == 0, "intent"] = "unrelated"
    out["tourism"] = out.intent.isin(TOURISM).astype(int)
    return out


def cohen_kappa(a, b, categories):
    a = pd.Categorical(a, categories=categories)
    b = pd.Categorical(b, categories=categories)
    table = pd.crosstab(a, b, dropna=False).reindex(index=categories, columns=categories, fill_value=0).to_numpy()
    n = table.sum()
    po = np.trace(table) / n
    pe = (table.sum(0) * table.sum(1)).sum() / n**2
    return (po - pe) / (1 - pe) if pe < 1 else float("nan"), po


def kappa_ci(a, b, categories, reps, seed):
    rng = np.random.default_rng(seed)
    a = np.asarray(a)
    b = np.asarray(b)
    values = []
    for _ in range(reps):
        idx = rng.integers(0, len(a), len(a))
        value, _ = cohen_kappa(a[idx], b[idx], categories)
        if not np.isnan(value):
            values.append(value)
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


parser = argparse.ArgumentParser()
parser.add_argument("--labeling-dir", default=str(config.REPO_ROOT / "labeling"))
parser.add_argument("--reps", type=int, default=2000)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

lab = Path(args.labeling_dir)
a = clean(read_any(lab / "h3_gold_rater_a.csv"))
b = clean(read_any(lab / "h3_gold_rater_b.csv"))
key = pd.read_csv(lab / "h3_gold_key.csv")[["sample_id", "period"]]
m = a.merge(b, on=["sample_id", "case"], suffixes=("_a", "_b")).merge(key, on="sample_id")
assert len(m) == len(a) == len(b)

schemes = {
    "is_place_mention": ("is_place_mention", [0, 1]),
    "intent_5": ("intent", LABELS),
    "tourism_binary": ("tourism", [0, 1]),
}
groups = {"all": m}
for case in sorted(m.case.unique()):
    groups[case] = m[m.case == case]
for period in sorted(m.period.unique()):
    groups[f"period_{period}"] = m[m.period == period]

rows = []
for scheme, (col, cats) in schemes.items():
    for gname, g in groups.items():
        k, po = cohen_kappa(g[f"{col}_a"], g[f"{col}_b"], cats)
        lo, hi = kappa_ci(g[f"{col}_a"].to_numpy(), g[f"{col}_b"].to_numpy(), cats, args.reps, args.seed)
        rows.append({"scheme": scheme, "group": gname, "n": len(g), "agreement": round(po, 3), "kappa": round(k, 3), "kappa_lo": round(lo, 3), "kappa_hi": round(hi, 3)})
result = pd.DataFrame(rows)

confusion = pd.crosstab(m.intent_a, m.intent_b).reindex(index=LABELS, columns=LABELS, fill_value=0)
disagree = m[(m.intent_a != m.intent_b) | (m.is_place_mention_a != m.is_place_mention_b)][["sample_id", "case", "is_place_mention_a", "is_place_mention_b", "intent_a", "intent_b"]]

out = config.RESULTS_DIR
out.mkdir(parents=True, exist_ok=True)
result.to_csv(out / "h3_gold_agreement.csv", index=False)
confusion.to_csv(out / "h3_gold_confusion_a_vs_b.csv")
disagree.to_csv(lab / "h3_gold_disagreements.csv", index=False)

metrics_path = config.METRICS_FILE
metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
metrics.setdefault("h3", {})["gold_agreement"] = {
    "n": int(len(m)),
    "rows": result.to_dict(orient="records"),
    "confusion_a_rows_b_cols": confusion.to_dict(),
    "n_disagreements": int(len(disagree)),
}
metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

print(result.to_string(index=False))
print()
print(confusion.to_string())
print("disagreements:", len(disagree))
