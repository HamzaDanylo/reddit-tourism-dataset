# Дані

| Шлях | Що це | Звідки | У git |
|---|---|---|---|
| `master_dataset.parquet` | 16 229 060 записів Reddit, 17 спільнот | [Google Drive](https://drive.google.com/file/d/1f9YSiA0Uww-KX0guZqnOkNuG0HwK7sRC/view?usp=sharing) або скрипти 01–03 | ні, 1,4 ГБ |
| `torrent_out/reddit/` | дампи Pushshift `RS_*.zst`, `RC_*.zst` | Academic Torrents, завантажуються вручну | ні |
| `raw_tmp/`, `parquet_parts/` | проміжні файли скриптів 01 і 02 | скрипти | ні |
| `external/trends_2018_2019/` | Google Trends, тижневі, одне вікно 2018–2019: «chernobyl tour», «dubrovnik», «dubrovnik game of thrones» | експорт з trends.google.com | так |
| `external/wikipedia/` | щоденні перегляди 15 статей англійської Вікіпедії, 2015-07…2019-12 | `scripts/18_fetch_wikipedia.py` | так |
| `external/official/dazv_*` | відвідувачі зони відчуження за місяцями, 2017–2019, і графік-джерело | сторінка ДАЗВ, перенесено вручну; посилання в `dazv_source.txt` | так |
| `external/official/dzs_*` | приїзди й ночівлі: Дубровницько-Неретванська жупанія, Хорватія, міста | ДЗС Хорватії; посилання в `dzs_sources.txt` | так |

Шлях до parquet можна передати аргументом `--parquet` або змінною `MASTER_PARQUET`. Папку із зовнішніми даними можна змінити змінною `EXTERNAL_DIR`.
