import pandas as pd
import glob
import os

script_dir = os.path.dirname(os.path.abspath(__file__))
search_pattern = os.path.join(script_dir, '*.csv')

# Шукаємо всі csv файли в цій конкретній папці
file_paths = glob.glob(search_pattern)

# Виключаємо фінальний файл на випадок повторних запусків
file_paths = [f for f in file_paths if 'final_dataset.csv' not in os.path.basename(f)]

print(f"Шукаємо файли у папці: {script_dir}")
print(f"Знайдено файлів для об'єднання: {len(file_paths)}")

if len(file_paths) == 0:
    print("ПОМИЛКА: Файли CSV досі не знайдено.")
else:
    #Завантажуємо всі файли
    dfs = []
    for file in file_paths:
        print(f"Завантажую: {os.path.basename(file)}...")
        temp_df = pd.read_csv(file, low_memory=False) 
        dfs.append(temp_df)

    df = pd.concat(dfs, ignore_index=True)

    #Зберігаємо фінальний датасет у ту ж папку
    final_filename = os.path.join(script_dir, 'final_dataset.csv')
    df.to_csv(final_filename, index=False)

    print("\n" + "="*50)
    print(" ДАНІ ДЛЯ ВАШОГО PDF-ЗВІТУ (СКОПІЮЙТЕ ЦІ ЦИФРИ)")
    print("="*50)

    # Розміри та підрахунки
    file_size_mb = os.path.getsize(final_filename) / (1024 * 1024)
    print(f"\n[Task 2d] Загальний розмір даних: {file_size_mb:.2f} MB")
    print(f"[Task 2d] Кількість рядків (records): {len(df)}")

    print(f"\n[Task 2e] Розподіл постів за сабреддітами:\n")
    print(df['subreddit'].value_counts())

    print("\n" + "="*50)
    print(" РОБІТЬ СКРІНШОТ ТАБЛИЦІ НИЖЧЕ ДЛЯ ЗВІТУ (Task 2b)")
    print("="*50)

    # Виведення перших 5 рядків
    try:
        display(df.head()) # Для Jupyter/Colab
    except NameError:
        print(df.head())   # Для звичайної консолі