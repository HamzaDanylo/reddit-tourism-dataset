import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

m = json.loads(config.METRICS_FILE.read_text(encoding="utf-8"))
tests = {
    "H5_2_episode_effect": m["wiki"]["H5_2"]["p_one_sided"],
    "H6a_chernobyl_shift": m["wiki"]["H6a"]["p_one_sided"],
    "H8_fandom_share": m["h8"]["fisher_p_one_sided"],
}
order = sorted(tests, key=tests.get)
k = len(order)
result, stop = {}, False
for i, name in enumerate(order):
    threshold = config.CONFIDENCE_LEVEL and (1 - config.CONFIDENCE_LEVEL) / (k - i)
    reject = (not stop) and tests[name] <= threshold
    stop = stop or not reject
    result[name] = {"p": tests[name], "holm_threshold": round(threshold, 4), "significant_after_holm": reject}
verdicts = {
    "H5_1": m["wiki"]["H5_1"]["verdict"],
    "H5_2": "supported" if result["H5_2_episode_effect"]["significant_after_holm"] and m["wiki"]["H5_2"]["effect_log"] > 0 else "not supported",
    "H5_3": m["wiki"]["H5_3"]["verdict"],
    "H5b": m["wiki"]["H5b"]["verdict"],
    "H6a": "supported" if result["H6a_chernobyl_shift"]["significant_after_holm"] and m["wiki"]["H6a"]["meets_100pct_threshold"] else "not supported",
    "H6b": "supported" if m["wiki"]["H6b"]["equivalent_within_15pct"] else "not supported",
    "H6c": m["wiki"]["H6c"]["verdict"],
    "H5c_dubrovnik_no_reaction": "supported" if m["wiki"]["H5c"]["dubrovnik"]["equivalent_within_10pct"] else "refuted",
    "H5c_season8_reaction": "supported" if m["wiki"]["H5c"]["season8_at_least_30pct"] else "not supported",
    "H8": m["h8"]["verdict"],
}
notes = [
    "H8: significant_after_holm refers to the one-sided Fisher test that Chernobyl authors are over-represented among Chernobyl community members; the preregistered H8 verdict ('fans are a minority') uses the share and difference thresholds, so a significant test and a supported verdict do not contradict each other. The over-representation comes from r/chernobyl, not from the show subreddits.",
    "H5_2: the preregistered Welch test is not significant; the analysis without the first episode is preregistered as descriptive and should be shown without a p-value next to the primary result.",
]
m["preregistered_summary"] = {"holm": result, "verdicts": verdicts, "notes": notes}
config.METRICS_FILE.write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(m["preregistered_summary"], ensure_ascii=False, indent=1))
