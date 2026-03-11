import pandas as pd
import numpy as np
import os
import json
import argparse
from datetime import datetime
from modeling.model_persistence import load_model


def predict_with_best_model(input_file: str, output_file: str = None):
    """Предсказывает тип трафика и создает подробный отчет"""

    # 1. Загружаем лучшую модель
    if not os.path.exists("best_model_info.json"):
        print(" Сначала обучите модель! Запустите: python model_training.py")
        return

    with open("best_model_info.json", 'r') as f:
        best_model_info = json.load(f)

    model_path = best_model_info.get('model_path')
    if not model_path:
        print(" Не найден путь к модели")
        return

    model, preprocessor = load_model(model_path)
    if not model or not preprocessor:
        print(" Не удалось загрузить модель")
        return

    print(f" Загружена модель: {best_model_info['model_name']}")

    # 2. Загружаем данные для предсказания
    if not os.path.exists(input_file):
        print(f" Файл не найден: {input_file}")
        return

    # 3. Создаем имя для выходного файла на основе входного
    input_filename = os.path.basename(input_file)
    input_name_without_ext = os.path.splitext(input_filename)[0]

    if output_file is None:
        output_file = f"prediction_{input_name_without_ext}.csv"

    # 4. Создаем текстовый отчет
    report_file = f"report_{input_name_without_ext}.txt"

    try:
        df = pd.read_csv(input_file)
        print(f" Загружено данных: {df.shape}")

        # Отделяем фичи от целевой переменной
        if 'type' in df.columns:
            X = df.drop('type', axis=1)
        else:
            X = df

        # Применяем препроцессор
        X_processed = preprocessor.transform(X)

        # Делаем предсказания
        predictions = model.predict(X_processed)
        probabilities = model.predict_proba(X_processed)

        # 5. Создаем подробные результаты
        results = []
        for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
            result = {
                'window_id': i + 1,
                'predicted_type': pred,
                'confidence': np.max(prob) * 100
            }

            # Добавляем вероятности для каждого класса
            for class_idx, class_name in enumerate(model.classes_):
                result[f'prob_{class_name}'] = prob[class_idx] * 100

            results.append(result)

        # 6. Сохраняем CSV с результатами
        results_df = pd.DataFrame(results)
        results_df.to_csv(output_file, index=False)

        # 7. Создаем текстовый отчет
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("=" * 50 + "\n")
            f.write("ОТЧЕТ О ПРЕДСКАЗАНИИ ТРАФИКА\n")
            f.write("=" * 50 + "\n\n")

            f.write(f"Файл: {input_filename}\n")
            f.write(f"Дата анализа: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Модель: {best_model_info['model_name']}\n")
            f.write(f"Точность модели: {best_model_info['accuracy']:.4f}\n\n")

            f.write("=" * 50 + "\n")
            f.write(" СТАТИСТИКА ПРЕДСКАЗАНИЙ\n")
            f.write("=" * 50 + "\n\n")

            f.write(f"Обработано окон: {len(results_df)}\n")

            # Основной тип трафика (самый частый)
            main_traffic_type = results_df['predicted_type'].mode()[0]
            main_type_count = (results_df['predicted_type'] == main_traffic_type).sum()
            main_type_percentage = (main_type_count / len(results_df)) * 100

            f.write(f"Основной тип трафика: {main_traffic_type}\n")
            f.write(f"Окон с этим типом: {main_type_count}/{len(results_df)} ({main_type_percentage:.1f}%)\n\n")

            # Распределение типов
            f.write("Распределение типов трафика:\n")
            type_counts = results_df['predicted_type'].value_counts()
            for traffic_type, count in type_counts.items():
                percentage = (count / len(results_df)) * 100
                f.write(f"  - {traffic_type}: {count} окон ({percentage:.1f}%)\n")

            f.write(f"\nСредняя уверенность: {results_df['confidence'].mean():.1f}%\n\n")

            # Детали по окнам
            f.write("=" * 50 + "\n")
            f.write("🔍 ДЕТАЛИ ПО ОКНАМ\n")
            f.write("=" * 50 + "\n\n")

            for _, row in results_df.iterrows():
                f.write(f"Окно {row['window_id']}: {row['predicted_type']} ({row['confidence']:.1f}% уверенность)\n")

        print(f" Результаты сохранены в: {output_file}")
        print(f" Отчет сохранен в: {report_file}")
        print(f" Обработано окон: {len(results_df)}")

        # Показываем краткую статистику в консоли
        print("\n СТАТИСТИКА ПРЕДСКАЗАНИЙ:")
        print(f"   Основной тип трафика: {main_traffic_type}")
        print(f"   Окон с основным типом: {main_type_count}/{len(results_df)} ({main_type_percentage:.1f}%)")
        print(f"   Средняя уверенность: {results_df['confidence'].mean():.1f}%")

    except Exception as e:
        print(f" Ошибка при предсказании: {e}")


def main():
    parser = argparse.ArgumentParser(description='Предсказание типа трафика с созданием отчета')
    parser.add_argument('--input', required=True, help='Входной CSV файл после обработки')
    parser.add_argument('--output', help='Выходной CSV файл (опционально)')

    args = parser.parse_args()

    print("=" * 50)
    print(" ЗАПУСК ПРЕДСКАЗАНИЯ С СОЗДАНИЕМ ОТЧЕТА")
    print("=" * 50)

    predict_with_best_model(args.input, args.output)


if __name__ == "__main__":
    main()