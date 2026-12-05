# Дані

| Файл / папка | Звідки береться | У Git |
|---|---|---|
| `torrent_out/reddit/` | Pushshift-дампи `.zst` (завантажуються вручну) | ні |
| `raw_tmp/` | крок 01 | ні |
| `parquet_parts/` | крок 02 | ні |
| `master_dataset.parquet` | крок 03 | ні |
| `chernobyl_intent_input.csv` | ноутбук, розділ 6 | ні |
| `chernobyl_intent_labeled.csv` | LLM-розмітка (скрипта в репозиторії немає), колонки `id,intent` | так |
| `dubrovnik_intent_input.csv` | ноутбук, розділ 6.3 | ні |
| `dubrovnik_intent_labeled.csv` | крок 05, колонки `id,intent` | так |
| `validation_50_results.csv` | ноутбук, розділ 6.2 | так |
| `time_series_Worldwide_*.csv` (4 файли) | експорт із Google Trends, точні назви вказані в розділі 7 ноутбука | ні |
