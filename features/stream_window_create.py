import pandas as pd
import numpy as np
from scipy.stats import skew
from typing import Optional


def calculate_features_stream(group: pd.DataFrame) -> pd.Series:
    """Вычисляет метрики задержки и джиттера для потока."""
    if group.empty:
        return pd.Series({'avg_delay': np.nan, 'jitter': np.nan})

    sent_packets = group[group['direction'] == 's']
    received_packets = group[group['direction'] == 'r']
    delays = []

    for i, (_, client_packet) in enumerate(sent_packets.iterrows()):
        if i >= 15:
            break

        min_delay = 0.4 if client_packet['type'] in ["conf_sim", "data_sim", "video_sim"] else 0.0
        response_packets = received_packets[received_packets['time'] > client_packet['time'] + min_delay]

        if not response_packets.empty:
            response = response_packets.sort_values('time').iloc[0]['time']
            delays.append(response - client_packet['time'])

    if delays:
        avg_delay = np.median(delays)
        jitter = np.std(delays) / np.mean(delays) if np.mean(delays) > 0 else 0
    else:
        avg_delay = np.nan
        jitter = np.nan

    return pd.Series({'avg_delay': avg_delay, 'jitter': jitter})


def calculate_features_for_stream(group: pd.DataFrame) -> pd.Series:
    """Вычисляет признаки для группы данных (stream_id, cw_id)."""
    if group.empty:
        return pd.Series({
            'total_bytes': np.nan, 'total_packets': np.nan,
            'client_sent_bytes': np.nan, 'client_received_bytes': np.nan,
            'is_unidirectional': np.nan, 'server_to_client_packet_ratio': np.nan,
            'client_to_server_packet_ratio': np.nan, 'server_to_client_bytes_ratio': np.nan,
            'client_to_server_bytes_ratio': np.nan, 'avg_inter_arrival_time': np.nan,
            'std_inter_arrival_time': np.nan, 'min_inter_arrival_time': np.nan,
            'max_inter_arrival_time': np.nan, 'avg_sent_time_delta': np.nan,
            'avg_received_time_delta': np.nan, 'packet_size_skew': np.nan,
            'std_packet_size': np.nan, 'avg_packet_size': np.nan,
            'min_packet_size': np.nan, 'max_packet_size': np.nan
        })

    total_bytes = group['data_len'].sum()
    total_packets = len(group)
    sent_packets = group[group['direction'] == 's']
    received_packets = group[group['direction'] == 'r']

    client_sent_bytes = sent_packets['data_len'].sum()
    client_received_bytes = received_packets['data_len'].sum()
    is_unidirectional = int(len(group['direction'].value_counts()) == 1)

    server_to_client_packets = len(received_packets)
    client_to_server_packets = len(sent_packets)
    server_to_client_bytes = received_packets['data_len'].sum()
    client_to_server_bytes = sent_packets['data_len'].sum()

    server_to_client_packet_ratio = server_to_client_packets / total_packets if total_packets else 0
    client_to_server_packet_ratio = client_to_server_packets / total_packets if total_packets else 0
    server_to_client_bytes_ratio = server_to_client_bytes / total_bytes if total_bytes else 0
    client_to_server_bytes_ratio = client_to_server_bytes / total_bytes if total_bytes else 0

    packet_times = group['time'].sort_values().values
    inter_arrival_times = np.diff(packet_times) if len(packet_times) > 1 else np.array([])

    avg_inter_arrival_time = np.mean(inter_arrival_times) if inter_arrival_times.size > 0 else np.nan
    std_inter_arrival_time = np.std(inter_arrival_times) if inter_arrival_times.size > 0 else np.nan
    min_inter_arrival_time = np.min(inter_arrival_times) if inter_arrival_times.size > 0 else np.nan
    max_inter_arrival_time = np.max(inter_arrival_times) if inter_arrival_times.size > 0 else np.nan

    def calculate_avg_time_delta(times):
        return np.mean(np.diff(times) * 1000) if len(times) > 1 else np.nan

    avg_sent_time_delta = calculate_avg_time_delta(sent_packets['time']) if len(sent_packets) > 0 else np.nan
    avg_received_time_delta = calculate_avg_time_delta(received_packets['time']) if len(
        received_packets) > 0 else np.nan

    packet_sizes = group['data_len'].values
    packet_size_skew = skew(packet_sizes) if len(packet_sizes) > 2 else np.nan
    std_packet_size = np.std(packet_sizes) if len(packet_sizes) > 0 else np.nan
    avg_packet_size = np.mean(packet_sizes) if len(packet_sizes) > 0 else np.nan
    min_packet_size = np.min(packet_sizes) if len(packet_sizes) > 0 else np.nan
    max_packet_size = np.max(packet_sizes) if len(packet_sizes) > 0 else np.nan

    return pd.Series({
        'total_bytes': total_bytes, 'total_packets': total_packets,
        'client_sent_bytes': client_sent_bytes, 'client_received_bytes': client_received_bytes,
        'is_unidirectional': is_unidirectional, 'server_to_client_packet_ratio': server_to_client_packet_ratio,
        'client_to_server_packet_ratio': client_to_server_packet_ratio,
        'server_to_client_bytes_ratio': server_to_client_bytes_ratio,
        'client_to_server_bytes_ratio': client_to_server_bytes_ratio,
        'avg_inter_arrival_time': avg_inter_arrival_time, 'std_inter_arrival_time': std_inter_arrival_time,
        'min_inter_arrival_time': min_inter_arrival_time, 'max_inter_arrival_time': max_inter_arrival_time,
        'avg_sent_time_delta': avg_sent_time_delta, 'avg_received_time_delta': avg_received_time_delta,
        'packet_size_skew': packet_size_skew, 'std_packet_size': std_packet_size,
        'avg_packet_size': avg_packet_size, 'min_packet_size': min_packet_size,
        'max_packet_size': max_packet_size
    })


def identify_streams_and_calculate_features(df: pd.DataFrame, internal_network: str = "192.168") -> pd.DataFrame:
    """Идентифицирует потоки и вычисляет признаки для каждого потока."""
    df = df.copy()

    df['direction'] = df['ip_src'].apply(lambda x: 's' if str(x).startswith(internal_network) else 'r')

    def generate_stream_identifier(row):
        if row['ip_src'] < row['ip_dst']:
            return f"{row['ip_src']}_{row['src_port']}_{row['ip_dst']}_{row['dst_port']}_{row['proto']}"
        else:
            return f"{row['ip_dst']}_{row['dst_port']}_{row['ip_src']}_{row['src_port']}_{row['proto']}"

    df['stream_identifier'] = df.apply(generate_stream_identifier, axis=1)
    stream_id_map = {id: i + 1 for i, id in enumerate(df['stream_identifier'].unique())}
    df['stream_id'] = df['stream_identifier'].map(stream_id_map)

    stream_features1 = df.groupby(['stream_id']).apply(calculate_features_stream).reset_index()
    stream_features2 = df.groupby(['cw_id', 'stream_id']).apply(calculate_features_for_stream).reset_index()

    df = df.merge(stream_features1, on='stream_id', how='left')
    df = df.merge(stream_features2, on=['cw_id', 'stream_id'], how='left')
    df = df.drop(columns=['stream_identifier'], errors='ignore')

    return df


def process_stream_features(input_file: str, output_file: str, internal_network: str = "192.168") -> None:
    """Обрабатывает объединенный датасет, добавляя признаки потоков."""
    print(f"Загружаем данные из: {input_file}")
    df = pd.read_csv(input_file)

    print(f"Исходные колонки: {list(df.columns)}")
    print(f"Размер до обработки: {df.shape}")

    print(f"Обрабатываем {len(df)} записей...")
    df_processed = identify_streams_and_calculate_features(df, internal_network)

    print(f"Колонки после обработки потоков: {list(df_processed.columns)}")
    print(f"Размер после обработки: {df_processed.shape}")

    numeric_columns = df_processed.select_dtypes(include=['float64']).columns
    for col in numeric_columns:
        df_processed[col] = df_processed[col].round(6)

    df_processed.to_csv(output_file, index=False, float_format='%.6f')
    print(f"Обработанные данные сохранены в: {output_file}")
    print(f"Итоговый размер: {df_processed.shape}")