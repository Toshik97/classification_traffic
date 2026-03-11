import pandas as pd
import os
from typing import List, Optional

import os
import pandas as pd
import numpy as np


def window_packets_renumbered(df: pd.DataFrame, cw: float = 5.0) -> pd.DataFrame:
    """Разбивает пакеты на временные окна и перенумеровывает их."""
    df = df.copy()

    df['time'] = pd.to_numeric(df['time'], errors='coerce')
    df = df.dropna(subset=['time'])

    if df.empty:
        return df

    df['time_from_start'] = (df['time'] - df['time'].iloc[0]).round(6)
    df['original_window_id'] = (df['time_from_start'] // cw).astype(int)

    unique_windows = df['original_window_id'].unique()
    window_mapping = {window: i + 1 for i, window in enumerate(unique_windows)}
    df['cw_id'] = df['original_window_id'].map(window_mapping)

    return df.drop('original_window_id', axis=1)


def process_all_files_with_windows(input_folder: str, output_folder: str, cw: float = 5.0) -> None:
    """Обрабатывает все CSV файлы в папке, добавляя временные окна."""
    os.makedirs(output_folder, exist_ok=True)

    csv_files = [f for f in os.listdir(input_folder) if f.endswith(".csv")]

    if not csv_files:
        print(f"В папке {input_folder} нет CSV файлов")
        return

    for filename in csv_files:
        try:
            input_path = os.path.join(input_folder, filename)
            output_path = os.path.join(output_folder, filename)

            df = pd.read_csv(input_path)
            df_with_windows = window_packets_renumbered(df, cw)
            df_with_windows.to_csv(output_path, index=False)

            print(f"✓ Обработан: {filename}")

        except Exception as e:
            print(f"✗ Ошибка: {filename} - {e}")


def combine_all_datasets(input_folder: str, output_file: str) -> pd.DataFrame:
    """Объединяет все CSV файлы в один датасет."""
    csv_files = [f for f in os.listdir(input_folder) if f.endswith(".csv")]

    if not csv_files:
        raise ValueError(f"В папке {input_folder} нет CSV файлов")

    all_dfs = []

    for filename in csv_files:
        try:
            file_path = os.path.join(input_folder, filename)
            df = pd.read_csv(file_path)
            all_dfs.append(df)
            print(f"✓ Загружен: {filename}")

        except Exception as e:
            print(f"✗ Ошибка загрузки {filename}: {e}")

    combined_df = pd.concat(all_dfs, ignore_index=True)

    # Округляем числовые колонки
    numeric_columns = combined_df.select_dtypes(include=['float64']).columns
    for col in numeric_columns:
        combined_df[col] = combined_df[col].round(6)

    combined_df.to_csv(output_file, index=False, float_format='%.6f')
    print(f"✓ Объединенный датасет: {output_file}")
    print(f"Размер: {combined_df.shape}")

    return combined_df