import json
import sys
import time
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

out = config.EXTERNAL_DIR / config.WIKI_FILE
out.parent.mkdir(parents=True, exist_ok=True)
rows = []
for group, articles in config.WIKI_ARTICLES.items():
    for article in articles:
        title = urllib.parse.quote(article, safe="")
        url = f"https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/{title}/daily/{config.WIKI_START}/{config.WIKI_END}"
        req = urllib.request.Request(url, headers={"User-Agent": config.WIKI_USER_AGENT})
        items = json.load(urllib.request.urlopen(req, timeout=60))["items"]
        for it in items:
            rows.append({"group": group, "article": article, "date": f"{it['timestamp'][:4]}-{it['timestamp'][4:6]}-{it['timestamp'][6:8]}", "views": int(it["views"])})
        print(article, len(items), flush=True)
        time.sleep(0.3)
df = pd.DataFrame(rows)
df.to_csv(out, index=False)
check = df[df.date.str.startswith("2017")].groupby("article").views.mean()
bad = [a for a, v in check.items() if v < 100 and a not in config.WIKI_NO_TITLE_CHECK]
meta = {"downloaded": date.today().isoformat(), "source": "Wikimedia REST API pageviews per-article, en.wikipedia, all-access, agent=user, daily", "rows": len(df), "title_check_mean_2017": {k: round(float(v), 1) for k, v in check.items()}, "failed_title_check": bad}
(out.parent / "pageviews_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(meta, ensure_ascii=False, indent=1))
