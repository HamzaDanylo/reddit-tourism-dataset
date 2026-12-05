# Ефект кінотуризму (set-jetting) на Reddit: Чорнобиль vs Дубровнік

Дослідження того, як серіали HBO («Чорнобиль», «Гра престолів») пов'язані з туристичним інтересом на Reddit.
Корпус: 16,2 млн записів із 18 сабредітів (2018-05 .. 2019-10, з перервою між сезонами).

Курс Computational Social Science, HW #3. Команда 13: Гамза Данило, Шегинський Андрій.

## Структура

```
scripts/     підготовка даних і LLM-розмітка (номер = порядок запуску)
notebooks/   06_eda.ipynb: аналіз і висновки
figures/     графіки з ноутбука
data/        локальні дані, див. data/README.md
```

## Пайплайн

```
.zst дампи -> 01 -> raw_tmp/*.csv -> 02 -> parquet_parts/ -> 03 -> master_dataset.parquet
                                                                   |-> 04 (перевірка якості)
                                                                   |-> 06 ноутбук <-> 05 LLM-розмітка
```

## Встановлення

Усі команди запускаються з кореня репозиторію.

```bash
python -m venv .venv
.venv\Scripts\activate        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Дані за замовчуванням лежать у `data/`. Іншу папку можна задати змінною `DATA_DIR`.

## Порядок запуску

Покладіть дампи Pushshift (`RS_*.zst`, `RC_*.zst`) у `data/torrent_out/reddit/`.

**1. Фільтрація дампів за сабредітами**
```bash
python scripts/01_zst_to_csv.py --input-dir data/torrent_out/reddit
```

**2. Очищення та конвертація в Parquet**
```bash
python scripts/02_clean_to_parquet.py --input data/raw_tmp --output data/parquet_parts/part_01.parquet
```

**3. Об'єднання та дедуплікація**
```bash
python scripts/03_merge_parquet.py
```

**4. Перевірка якості**
```bash
python scripts/04_check_master_dataset.py
```

**5-6. Аналіз і LLM-розмітка**

Скрипт 05 потребує файл, який створює ноутбук, тому порядок такий:

1. Відкрийте `notebooks/06_eda.ipynb` і виконайте комірки по порядку до розділу 6. Він створює `chernobyl_intent_input.csv`.
2. Далі використовується готовий `data/chernobyl_intent_labeled.csv` (див. «Обмеження відтворюваності»).
3. Виконайте комірки до кінця розділу 6.2, потім першу комірку розділу 6.3. Вона створює `dubrovnik_intent_input.csv`.
4. Якщо `data/dubrovnik_intent_labeled.csv` ще немає, задайте ключ і запустіть:
   ```bash
   export GEMINI_API_KEY="ваш_ключ"      # PowerShell: $env:GEMINI_API_KEY="ваш_ключ"
   python scripts/05_classify_intents.py
   ```
5. Виконайте решту комірок. Для розділу 7 потрібні CSV з Google Trends.

Ключ API не записуйте в код і не комітьте.

## Обмеження відтворюваності

- Скрипта для розмітки Чорнобиля в репозиторії немає: використовуються готові мітки з `data/chernobyl_intent_labeled.csv`.
- Вибірка Дубровніка формується із запиту без `ORDER BY`, тому на іншій машині вона може відрізнятися від уже розміченої. Тоді збігатимуться не всі `id`.
- Повторна LLM-розмітка може дати дещо інші результати.
- Версії бібліотек у `requirements.txt` не зафіксовані.
