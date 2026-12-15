import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Literal

import duckdb
import pandas as pd
from google import genai
from google.genai import types
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

SYSTEM_PROMPT = """You label Reddit records from travel subreddits that mention a specific place (Chernobyl or Dubrovnik).
For each record you get the place, the title of the thread the record belongs to, and the record text. Read the text together with the thread title.

Return two labels per record.

1. is_place_mention (true or false; below 1 means true and 0 means false)
1 = the record talks about the place as a real place: a trip, a tour, a holiday, impressions, advice, a question, its history or the disaster site.
0 = the word appears but the place is not discussed: a metaphor ("Chernobyl-style cleanup"), only the HBO series or Game of Thrones without any trip, a joke, an incidental word in a list.
If is_place_mention is 0, intent must be "unrelated".

2. intent: look at what the author of the record does. Check in this order and take the first that applies:
- already_visited: the author describes their own past trip to this place (even if they also give advice).
- logistics_question: the author asks a concrete question about a trip: how to get there, prices, which tour, safety, permits, when to go, where to stay.
- planning_to_visit: the author says they plan, want or are going to visit, or builds an itinerary, without a concrete question.
- travel_advice: the author gives advice or a recommendation about visiting, without saying they have been there and without asking anything.
- unrelated: anything else: the series, history, politics, memes, news without the author's own plan or advice.

Whether the trip is motivated by the series does not matter; an ordinary beach holiday in Dubrovnik is labelled the same way as a fan trip.

Examples:
"This summer we go to Croatia: Split, Hvar, Dubrovnik" -> 1, planning_to_visit
"Going to Dubrovnik in July, where should we stay?" -> 1, logistics_question
"We were in Dubrovnik last summer, the old town is amazing but crowded" -> 1, already_visited
"Dubrovnik is very crowded in summer, go in September" (no own visit) -> 1, travel_advice
Reply to someone's itinerary: "add Dubrovnik for a couple of days" -> 1, travel_advice
"Watched the show and now I want to go to Chernobyl" -> 1, planning_to_visit
"I'm going in June, any tips?" -> 1, logistics_question
"Dubrovnik is King's Landing from the show" (no trip) -> 0, unrelated
"HBO's Chernobyl is the best series this year" -> 0, unrelated
Discussion of the 1986 accident, liquidators, radiation without a trip -> 1, unrelated
News "Chernobyl tourism boom after the series" without the author's own plan or advice -> 1, unrelated
A short reply that cannot be understood even with the thread title ("yes, agreed") -> unrelated.

Return one result for every input id."""


class Item(BaseModel):
    id: str
    is_place_mention: bool
    intent: Literal["already_visited", "logistics_question", "planning_to_visit", "travel_advice", "unrelated"]


class Batch(BaseModel):
    results: list[Item]


parser = argparse.ArgumentParser()
parser.add_argument("--parquet", default=str(config.MASTER_PARQUET))
parser.add_argument("--input", default=str(config.RESULTS_DIR / "h3_mentions.csv"))
parser.add_argument("--output", default=str(config.RESULTS_DIR / "h3_llm_labels.jsonl"))
parser.add_argument("--stage", choices=["extract", "classify", "all"], default="all")
parser.add_argument("--max-batches", type=int, default=0)
parser.add_argument("--models", default=",".join(config.H3_MODELS))
args = parser.parse_args()


def placeholders(count):
    return ", ".join(["?"] * count)


def extract():
    con = duckdb.connect()
    con.execute("SET memory_limit='2GB'")
    con.execute(f"SET temp_directory='{(config.TMP_DIR / 'duck').as_posix()}'")
    parquet_sql = str(Path(args.parquet)).replace("'", "''")
    con.execute(f"CREATE VIEW reddit AS SELECT * FROM read_parquet('{parquet_sql}')")
    months = list(config.BASELINE_MONTHS) + list(config.PRE_PREMIERE_MONTHS) + list(config.POST_PREMIERE_MONTHS)
    frames = []
    for case, pattern in (("chernobyl", config.CHERNOBYL_PATTERN), ("dubrovnik", config.DUBROVNIK_PATTERN)):
        sql = f"""
WITH cand AS (
  SELECT id, content_type, subreddit, year_month, author, link_id, title,
    LEFT(TRIM(COALESCE(title, '') || ' ' || COALESCE(text, '')), {config.H3_MAX_CHARS}) AS full_text
  FROM reddit
  WHERE subreddit IN ({placeholders(len(config.TOURISM_SUBREDDITS))})
    AND year_month IN ({placeholders(len(months))})
    AND author IS NOT NULL
    AND lower(author) NOT IN ({placeholders(len(config.EXCLUDED_AUTHORS))})
    AND NOT regexp_matches(lower(author), ?)
    AND regexp_matches(lower(COALESCE(title, '') || ' ' || COALESCE(text, '')), ?)
)
SELECT c.id, c.content_type, c.subreddit, c.year_month, c.author, c.full_text,
  LEFT(COALESCE(CASE WHEN c.content_type = 'submission' THEN c.title ELSE t.title END, ''), {config.H3_TITLE_CHARS}) AS thread_title
FROM cand c
LEFT JOIN (SELECT id, title FROM reddit WHERE content_type = 'submission') t
  ON c.content_type <> 'submission' AND t.id = substr(c.link_id, 4)
"""
        params = list(config.TOURISM_SUBREDDITS) + months + list(config.EXCLUDED_AUTHORS) + [config.BOT_NAME_PATTERN, pattern]
        f = con.execute(sql, params).df()
        f.insert(0, "case", case)
        frames.append(f)
    out = pd.concat(frames, ignore_index=True)
    out["full_text"] = out.full_text.str.replace(r"\s+", " ", regex=True).str.strip()
    out["uid"] = out.case + ":" + out.id
    out["author"] = out.author.map(config.pseudonym)
    out.to_csv(args.input, index=False)
    print(out.groupby(["case", "year_month"]).size().unstack(0).to_string())
    print("total", len(out))


def load_key():
    if os.getenv("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"]
    env_file = config.REPO_ROOT / ".env"
    if not env_file.exists():
        raise SystemExit("Set GEMINI_API_KEY in the environment or in .env at the repository root.")
    return re.search(r"GEMINI_API_KEY\s*=\s*(.*)", env_file.read_text(encoding="utf-8")).group(1).strip().strip("\"'")


def done_ids(path):
    ids = set()
    if Path(path).exists():
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                ids.add(json.loads(line)["uid"])
    return ids


def call(client, model, payload):
    resp = client.models.generate_content(
        model=model,
        contents="Label these records:\n" + json.dumps(payload, ensure_ascii=False),
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=Batch,
        ),
    )
    parsed = resp.parsed if resp.parsed is not None else Batch.model_validate_json(resp.text)
    return parsed.results


def classify():
    data = pd.read_csv(args.input, dtype={"id": str}).fillna({"thread_title": ""})
    done = done_ids(args.output)
    todo = data[~data.uid.isin(done)]
    print("to classify", len(todo), "already", len(done), flush=True)
    client = genai.Client(api_key=load_key())
    models = args.models.split(",")
    batches = [todo.iloc[i : i + config.H3_BATCH_SIZE] for i in range(0, len(todo), config.H3_BATCH_SIZE)]
    if args.max_batches:
        batches = batches[: args.max_batches]
    with open(args.output, "a", encoding="utf-8") as out:
        for bi, batch in enumerate(batches):
            payload = [
                {"id": r.uid, "place": r.case.capitalize(), "thread_title": r.thread_title, "text": r.full_text}
                for r in batch.itertuples()
            ]
            expected = set(batch.uid)
            result = None
            for model in models:
                for attempt in range(4):
                    try:
                        items = call(client, model, payload)
                        got = {i.id: i for i in items if i.id in expected}
                        if set(got) != expected:
                            raise ValueError(f"missing {len(expected - set(got))} ids")
                        result = (model, got)
                        break
                    except Exception as e:
                        wait = 5 * 2**attempt
                        print(f"batch {bi} model {model} attempt {attempt}: {str(e)[:160]} -> wait {wait}s", flush=True)
                        time.sleep(wait)
                if result:
                    break
            if not result:
                print(f"batch {bi} failed on all models", flush=True)
                continue
            model, got = result
            for uid in batch.uid:
                i = got[uid]
                out.write(json.dumps({"uid": uid, "model": model, "is_place_mention": int(i.is_place_mention), "intent": i.intent}) + "\n")
            out.flush()
            print(f"batch {bi + 1}/{len(batches)} ok via {model}", flush=True)


if args.stage in ("extract", "all"):
    extract()
if args.stage in ("classify", "all"):
    classify()
