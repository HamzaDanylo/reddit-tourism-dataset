import os
import json
import time
from pathlib import Path
import pandas as pd
from typing import Literal
from pydantic import BaseModel
from tqdm import tqdm
from google import genai
from google.genai import types

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

class IntentItem(BaseModel):
    id: str
    intent: Literal["planning_to_visit", "already_visited", "logistics_question", "unrelated"]

class BatchResult(BaseModel):
    results: list[IntentItem]

SYSTEM_PROMPT = """
Ти — дослідник даних у проєкті про кінотуризм (set-jetting).
Класифікуй кожен допис/коментар із Reddit, де згадується Дубровнік, за однією з 4 категорій:
- "planning_to_visit": автор планує поїздку до Дубровніка/Хорватії, хоче поїхати або складає маршрут.
- "logistics_question": конкретне питання про транспорт, житло, ціни, квитки, натовпи, локації зйомок GoT або організацію поїздки.
- "already_visited": автор уже був у Дубровніку та ділиться досвідом, фото, порадами або відгуками про поїздку.
- "unrelated": обговорення Game of Thrones / King's Landing, політики, спорту, новин або оффтоп без особистого туристичного наміру чи досвіду.
"""

DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
df = pd.read_csv(DATA_DIR / "dubrovnik_intent_input.csv")
out_path = DATA_DIR / "dubrovnik_intent_labeled.csv"

if os.path.exists(out_path):
    done_df = pd.read_csv(out_path)
    done_ids = set(done_df["id"].astype(str))
else:
    done_df = pd.DataFrame(columns=["id", "intent"])
    done_ids = set()

todo_df = df[~df["id"].astype(str).isin(done_ids)].copy()
print(f"Залишилося класифікувати: {len(todo_df)} із {len(df)}")

BATCH_SIZE = 60
rows = todo_df[["id", "full_text"]].to_dict(orient="records")

for i in tqdm(range(0, len(rows), BATCH_SIZE)):
    batch = rows[i : i + BATCH_SIZE]
    payload = json.dumps(batch, ensure_ascii=False)

    for attempt in range(5):  # до 5 спроб на один батч
        try:
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=f"Класифікуй ці дописи:\n{payload}",
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    response_mime_type="application/json",
                    response_schema=BatchResult,
                    temperature=0.0,
                ),
            )
            parsed = BatchResult.model_validate_json(response.text)
            batch_out = pd.DataFrame([item.model_dump() for item in parsed.results])
            done_df = pd.concat([done_df, batch_out], ignore_index=True)
            done_df.drop_duplicates(subset=["id"], keep="last").to_csv(out_path, index=False)
            time.sleep(2.0)
            break  # успіх — виходимо з циклу спроб
        except Exception as e:
            if "429" in str(e):
                print(f"Квоту вичерпано на батчі {i}: {e}")
                raise SystemExit(1)
            wait_sec = 10 * (attempt + 1)
            print(f"Помилка на батчі {i} (спроба {attempt + 1}/5): {e}. Чекаю {wait_sec}с...")
            time.sleep(wait_sec)
            

print("Готово! Результати збережено у", out_path)