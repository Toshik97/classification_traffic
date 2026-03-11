import pandas as pd
import numpy as np
from typing import List, Optional


def remove_columns(df: pd.DataFrame, columns_to_remove: List[str]) -> pd.DataFrame:
    """Удаляет указанные столбцы из DataFrame."""
    existing_columns = [col for col in columns_to_remove if col in df.columns]
    print(f"   Удаляем колонки: {existing_columns}")
    return df.drop(columns=existing_columns)


def aggregate_by_window_stream_id(df: pd.DataFrame) -> pd.DataFrame:
    """Агрегирует данные по window_stream_id с различными статистиками."""
    print(f"   Агрегируем по window_stream_id. До: {df.shape}")

    if 'window_stream_id' not in df.columns:
        print("   window_stream_id не найден, пропускаем агрегацию")
        return df

    # Только существующие колонки
    existing_cols = df.columns.tolist()

    # Колонки для разных агрегаций (только те что есть)
    cols_to_mean = [col for col in existing_cols
                    if col not in ['window_stream_id', 'type', 'avg_delay', 'jitter']]

    cols_to_var = [col for col in ['interArrivalTimeMean', 'packetSizeSum', 'packetSizeMean', 'packetSizeStd']
                   if col in existing_cols]

    cols_to_median = [col for col in ['avg_delay', 'jitter'] if col in existing_cols]

    # Словарь агрегации
    agg_dict = {}

    for col in cols_to_mean:
        agg_dict[col] = 'mean'

    for col in cols_to_median:
        agg_dict[col] = 'median'

    for col in cols_to_var:
        agg_dict[col] = 'var'

    if 'type' in df.columns:
        agg_dict['type'] = 'first'

    print(f"   Агрегация по {len(agg_dict)} колонкам")

    # Выполняем агрегацию
    result = df.groupby('window_stream_id').agg(agg_dict).reset_index()
    print(f"   После агрегации: {result.shape}")

    return result





def prepare_for_ml(input_file: str, output_file: str) -> pd.DataFrame:
    """
    Финальная подготовка данных для ML.
    """
    print(f" ML подготовка: {input_file}")

    try:
        df = pd.read_csv(input_file)
        print(f"   Загружено: {df.shape}, колонки: {list(df.columns)}")

        # 1. Удаляем ненужные колонки
        print("1. Удаляем ненужные колонки...")
        columns_to_remove = [
            'data_len', 'time', 'cw_id', 'proto', 'ip_src', 'ip_dst',
            'stream_id', 'src_port', 'dst_port', 'direction', 'window_id', 'is_unidirectional','client_to_server_bytes_ratio',
            'std_inter_arrival_time', 'max_inter_arrival_time', 'avg_packet_size', 'pktsCount', 'packetSizeSum', 'packetSizeRange',
            'total_packets', 'client_sent_bytes', 'client_to_server_packet_ratio', 'server_to_client_bytes_ratio'
        ]
        df = remove_columns(df, columns_to_remove)
        print(f"   После удаления колонок: {df.shape}")

        # 2. Агрегируем
        print("2. Агрегируем по window_stream_id...")
        df = aggregate_by_window_stream_id(df)

        if 'window_stream_id' in df.columns:
            df = df.drop(columns=['window_stream_id'])
            print("   Удалили window_stream_id")

        # 3. Заполняем пропуски
        print("3. Заполняем пропуски...")
        df = df.fillna(0)
        print(f"   После заполнения пропусков: {df.shape}")



        # 5. Сохраняем
        df.to_csv(output_file, index=False, float_format='%.6f')
        print(f" Финальный датасет: {output_file}")
        print(f"   Размер: {df.shape}")
        print(f"   Колонки: {list(df.columns)}")

        return df

    except Exception as e:
        print(f" Ошибка в prepare_for_ml: {e}")
        raise