import os
import argparse
import pandas as pd
from features.Predprocessing import add_file_type_column
from features.time_window_create  import process_all_files_with_windows, combine_all_datasets
from features.stream_window_create import process_stream_features
from features.advanced_processing import advanced_processing_pipeline
from features.ml_preprocessing import prepare_for_ml


def create_folder_if_not_exists(folder_path):
    """Создает папку если она не существует"""
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
        print(f" Создана папка: {folder_path}")

def process_training_data():
    """Обрабатывает данные для обучения"""
    print("=" * 60)
    print(" ОБРАБОТКА ДАННЫХ ДЛЯ ОБУЧЕНИЯ")
    print("=" * 60)

    # Папки для обучения
    train_input = "data/train_csv_new"
    train_output = "data/train_processed"

    create_folder_if_not_exists(train_output)
    create_folder_if_not_exists(f"{train_output}/processed_csv")
    create_folder_if_not_exists(f"{train_output}/windowed_csv")

    # 1. Предобработка
    print("1. Базовая предобработка...")
    add_file_type_column(train_input, f"{train_output}/processed_csv")

    # 2. Временные окна
    print("2. Создание временных окон...")
    process_all_files_with_windows(f"{train_output}/processed_csv", f"{train_output}/windowed_csv", cw=5.0)

    # 3. Объединение
    print("3. Объединение данных...")
    combine_all_datasets(f"{train_output}/windowed_csv", f"{train_output}/combined_dataset.csv")

    # 4. Обработка потоков
    print("4. Обработка потоков...")
    process_stream_features(f"{train_output}/combined_dataset.csv", f"{train_output}/stream_features.csv")

    # 5. Продвинутая обработка
    print("5. Продвинутая обработка...")
    advanced_processing_pipeline(f"{train_output}/stream_features.csv", f"{train_output}/advanced_features.csv")

    # 6. Подготовка для ML
    print("6. Подготовка для ML...")
    prepare_for_ml(f"{train_output}/advanced_features.csv", f"{train_output}/final_ml_dataset.csv")

    print("Данные для обучения готовы!")

def process_prediction_data():
    """Обрабатывает данные для предсказания"""
    print("=" * 60)
    print(" ОБРАБОТКА ДАННЫХ ДЛЯ ПРЕДСКАЗАНИЯ")
    print("=" * 60)

    # Папки для предсказания
    predict_input = "data/predict_csv_new"
    predict_output = "data/predict_processed"

    create_folder_if_not_exists(predict_output)
    create_folder_if_not_exists(f"{predict_output}/processed_csv")
    create_folder_if_not_exists(f"{predict_output}/windowed_csv")

    # Тот же пайплайн обработки
    print("1. Базовая предобработка...")
    add_file_type_column(predict_input, f"{predict_output}/processed_csv")

    print("2. Создание временных окон...")
    process_all_files_with_windows(f"{predict_output}/processed_csv", f"{predict_output}/windowed_csv", cw=5.0)

    print("3. Объединение данных...")
    combine_all_datasets(f"{predict_output}/windowed_csv", f"{predict_output}/combined_dataset.csv")

    print("4. Обработка потоков...")
    process_stream_features(f"{predict_output}/combined_dataset.csv", f"{predict_output}/stream_features.csv")

    print("5. Продвинутая обработка...")
    advanced_processing_pipeline(f"{predict_output}/stream_features.csv", f"{predict_output}/advanced_features.csv")

    print("6. Подготовка для ML...")
    prepare_for_ml(f"{predict_output}/advanced_features.csv", f"{predict_output}/final_ml_dataset.csv")

    print(" Данные для предсказания готовы!")

def train_model():
    """Обучает модель на обработанных данных"""
    print("=" * 60)
    print("🤖 ОБУЧЕНИЕ МОДЕЛИ")
    print("=" * 60)

    # Запускаем скрипт обучения
    os.system("python model_training.py --input data/train_processed/final_ml_dataset.csv")

    print(" Модель обучена!")

def predict_with_model():
    """Делает предсказания на новых данных"""
    print("=" * 60)
    print(" ПРЕДСКАЗАНИЕ НА НОВЫХ ДАННЫХ")
    print("=" * 60)

    # Запускаем скрипт предсказания
    os.system("python predict_raw_traffic.py --input data/predict_processed/final_ml_dataset.csv --output predictions.csv")

    print(" Предсказания готовы!")

def check_processing_steps():
    """Проверяет что оба набора данных прошли все этапы обработки"""
    print("🔍 ПРОВЕРКА ОБРАБОТКИ ДАННЫХ:")
    print("=" * 50)

    files_to_check = [
        "train_processed/combined_dataset.csv",
        "train_processed/stream_features.csv",
        "train_processed/advanced_features.csv",
        "train_processed/final_ml_dataset.csv",
        "predict_processed/combined_dataset.csv",
        "predict_processed/stream_features.csv",
        "predict_processed/advanced_features.csv",
        "predict_processed/final_ml_dataset.csv"
    ]

    for file in files_to_check:
        full_path = f"data/{file}"
        if os.path.exists(full_path):
            try:
                df = pd.read_csv(full_path)
                print(f" {file}: {df.shape} колонки: {len(df.columns)}")
            except:
                print(f" {file}: Файл есть но не читается")
        else:
            print(f" {file}: Файл не существует")

def main():
    """Главная функция"""
    parser = argparse.ArgumentParser(description='Полный pipeline обработки и предсказания')
    parser.add_argument('--mode', choices=['train', 'predict', 'full'], default='full',
                        help='Режим работы: train (только обучение), predict (только предсказание), full (полный цикл)')

    args = parser.parse_args()

    # Создаем основные папки если их нет
    create_folder_if_not_exists("data")
    create_folder_if_not_exists("data/train_csv_new")
    create_folder_if_not_exists("data/predict_csv_new")

    if args.mode == 'train':
        process_training_data()
        train_model()

    elif args.mode == 'predict':
        process_prediction_data()
        predict_with_model()

    else:  # full
        process_training_data()
        train_model()
        process_prediction_data()
        predict_with_model()

    # Проверяем результаты обработки
    check_processing_steps()

    print("=" * 60)
    print(" ВСЕ ОПЕРАЦИИ ЗАВЕРШЕНЫ!")
    print("=" * 60)

if __name__ == "__main__":
    main()