import pandas as pd
import numpy as np
from typing import Set


def create_window_stream_id(df: pd.DataFrame) -> pd.DataFrame:
    """
    Создает уникальные идентификаторы для пар (окно, поток).
    """
    df = df.copy()

    # Создаем уникальные пары (cw_id, stream_id)
    df['window_stream_pair'] = df['cw_id'].astype(str) + '_' + df['stream_id'].astype(str)

    # Создаем словарь для сопоставления пар с уникальными номерами
    unique_pairs = df['window_stream_pair'].unique()
    pair_mapping = {pair: i + 1 for i, pair in enumerate(unique_pairs)}

    # Применяем сопоставление для создания window_stream_id
    df['window_stream_id'] = df['window_stream_pair'].map(pair_mapping)

    # Удаляем вспомогательный столбец
    df = df.drop('window_stream_pair', axis=1)

    return df


def filter_small_streams(df: pd.DataFrame, threshold: int = 3000) -> pd.DataFrame:
    """
    Фильтрует потоки с суммарным объемом данных меньше threshold.
    """
    # Группируем по window_stream_id и вычисляем сумму data_len
    grouped = df.groupby(['window_stream_id'])
    summed_data_len = grouped['data_len'].sum()

    # Фильтруем группы, оставляя только те, где суммарная data_len >= threshold
    valid_groups = summed_data_len[summed_data_len >= threshold].index

    # Фильтруем исходный DataFrame
    filtered_df = df[df['window_stream_id'].isin(valid_groups)]

    print(f"Отфильтровано {len(df) - len(filtered_df)} строк с суммарным объемом < {threshold}")
    return filtered_df


def calculate_features(window_df: pd.DataFrame) -> pd.Series:
    """
    Вычисляет признаки для одного временного окна в рамках потока.
    """
    pkts_count = len(window_df)
    s_count = len(window_df[window_df['direction'] == 's'])
    r_count = len(window_df[window_df['direction'] == 'r'])

    pkts_count_sr_ratio = s_count / r_count if r_count > 0 else s_count

    interarrival_times = np.diff(window_df['time_from_start'].values)
    inter_arrival_time_mean = np.mean(interarrival_times) if len(interarrival_times) > 0 else 0

    packet_size_sum = window_df['data_len'].sum()
    packet_sizes = window_df['data_len'].values
    packet_size_mean = np.mean(packet_sizes) if len(packet_sizes) > 0 else 0
    packet_size_std = np.std(packet_sizes) if len(packet_sizes) > 0 else 0

    packet_size_range = np.max(packet_sizes) - np.min(packet_sizes) if len(packet_sizes) > 0 else 0

    packet_size_sum_sr_ratio = packet_size_sum / pkts_count_sr_ratio if pkts_count_sr_ratio > 0 else packet_size_sum

    return pd.Series({
        'pktsCount': pkts_count,
        'pktsCount_SR_ratio': pkts_count_sr_ratio,
        'interArrivalTimeMean': inter_arrival_time_mean,
        'packetSizeSum': packet_size_sum,
        'packetSizeSum_SR_ratio': packet_size_sum_sr_ratio,
        'packetSizeMean': packet_size_mean,
        'packetSizeStd': packet_size_std,
        'packetSizeRange': packet_size_range
    })


def create_features_in_numbered_windows_per_stream_and_merge3(df: pd.DataFrame,
                                                              window_size: float = 0.5,
                                                              time_column: str = "time") -> pd.DataFrame:
    """
    Создает признаки в нумерованных окнах для каждого потока.
    """
    df = df.copy()

    # 1. Calculate time_from_start within each stream
    def calculate_time_from_start(stream_df):
        stream_df['time_from_start'] = stream_df[time_column] - stream_df[time_column].iloc[0]
        return stream_df

    df = df.groupby('stream_id', group_keys=False).apply(calculate_time_from_start)

    # 2. Assign Time-Based Window IDs based on time_from_start
    def assign_time_window_id(stream_df):
        stream_df['time_window_id'] = (stream_df['time_from_start'] // window_size).astype(int)
        return stream_df

    df = df.groupby('stream_id', group_keys=False).apply(assign_time_window_id)

    # 3. Assign Sequential Window Numbers within each stream
    def assign_sequential_window_numbers(stream_df):
        unique_time_window_ids = stream_df['time_window_id'].unique()
        window_number_map = {time_window_id: i + 1 for i, time_window_id in enumerate(unique_time_window_ids)}
        stream_df['window_id'] = stream_df['time_window_id'].map(window_number_map)
        return stream_df

    df = df.groupby('stream_id', group_keys=False).apply(assign_sequential_window_numbers)

    # 4. Aggregate by Stream and Window - Calculate Features
    windowed_df = df.groupby(['stream_id', 'window_id']).apply(calculate_features).reset_index()

    # 5. Merge the windowed features back into the original DataFrame
    merged_df = pd.merge(df, windowed_df, on=['stream_id', 'window_id'], how='left')

    # 6. Drop the temporary columns
    merged_df = merged_df.drop(columns=['time_from_start', 'time_window_id'])

    return merged_df


def advanced_processing_pipeline(input_file: str, output_file: str,
                                 filter_threshold: int = 3000,
                                 window_size: float = 0.5) -> None:
    """
    Продвинутая обработка с фильтрацией и созданием признаков окон.
    """
    print(f"Загружаем данные для продвинутой обработки: {input_file}")
    df = pd.read_csv(input_file)

    print("1. Создаем window_stream_id...")
    df = create_window_stream_id(df)

    print("2. Фильтруем маленькие потоки...")
    df = filter_small_streams(df, filter_threshold)

    print("3. Создаем признаки в нумерованных окнах...")
    df_processed = create_features_in_numbered_windows_per_stream_and_merge3(df, window_size)

    # Округляем числовые колонки до 6 знаков
    numeric_columns = df_processed.select_dtypes(include=['float64']).columns
    for col in numeric_columns:
        df_processed[col] = df_processed[col].round(6)

    df_processed.to_csv(output_file, index=False, float_format='%.6f')
    print(f"Продвинутая обработка завершена. Результат сохранен: {output_file}")
    print(f"Размер результата: {df_processed.shape[0]} строк, {df_processed.shape[1]} столбцов")