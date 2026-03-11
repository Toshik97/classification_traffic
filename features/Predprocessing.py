import os
import pandas as pd
from typing import Optional, Tuple
import re


def extract_ports(info: str) -> Tuple[str, str]:
    """Извлекает порты источника и назначения из строки 'Info'."""
    if pd.isna(info):
        return "No", "No"

    port_pattern = r'(\d+)\s*>\s*(\d+)'
    match = re.search(port_pattern, str(info))

    if match:
        return match.group(1), match.group(2)

    return "No", "No"


def process_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Добавляет столбцы 'src_port' и 'dst_port', извлекая их из столбца 'Info'."""
    if 'Info' not in df.columns:
        print("Предупреждение: Столбец 'Info' отсутствует. Пропускаем извлечение портов.")
        return df

    try:
        ports_df = df['Info'].apply(lambda x: pd.Series(extract_ports(x),
                                                        index=['src_port', 'dst_port']))
        df = pd.concat([df, ports_df], axis=1)
        return df

    except Exception as e:
        print(f"Ошибка в process_dataframe: {e}")
        return df


def rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Переименовывает столбцы DataFrame."""
    column_mapping = {
        'Time': 'time',
        'Protocol': 'proto',
        'Length': 'data_len',
        'Source': 'ip_src',
        'Destination': 'ip_dst',
        'src_port': 'src_port',
        'dst_port': 'dst_port',
        'type': 'type'
    }

    existing_columns = {col: column_mapping[col] for col in column_mapping if col in df.columns}
    df = df.rename(columns=existing_columns)
    return df


def select_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Выбирает определенные столбцы DataFrame."""
    selected_columns = ['time', 'proto', 'data_len', 'ip_src', 'ip_dst', 'src_port', 'dst_port', 'type']
    existing_columns = [col for col in selected_columns if col in df.columns]

    if not existing_columns:
        print("Предупреждение: Ни один из ожидаемых столбцов не найден.")
        return df

    return df[existing_columns]


def one_type(df: pd.DataFrame) -> pd.DataFrame:
    """Выполняет последовательность операций над DataFrame."""
    df = process_dataframe(df)
    df = rename_columns(df)
    df = select_columns(df)
    return df


def add_file_type_column(input_folder: str, output_folder: str) -> None:
    """
    Обрабатывает все CSV файлы в папке, добавляет столбец 'type'
    на основе имени файла и применяет обработку one_type.
    """
    os.makedirs(output_folder, exist_ok=True)

    csv_files = [f for f in os.listdir(input_folder) if f.endswith(".csv")]

    if not csv_files:
        print(f"В папке {input_folder} не найдено CSV файлов.")
        return

    print(f"Найдено {len(csv_files)} CSV файлов для обработки...")

    for filename in csv_files:
        try:
            file_name_no_ext = os.path.splitext(filename)[0]
            file_type = file_name_no_ext.split("_")[0]

            input_path = os.path.join(input_folder, filename)
            output_path = os.path.join(output_folder, filename)

            print(f"Обрабатываем: {filename} (type: {file_type})")

            df = pd.read_csv(input_path)
            df["type"] = file_type
            df = one_type(df)

            df.to_csv(output_path, index=False)
            print(f"✓ Успешно обработан: {filename}")

        except Exception as e:
            print(f"✗ Ошибка при обработке {filename}: {str(e)}")