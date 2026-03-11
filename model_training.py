import pandas as pd
import numpy as np
from modeling.data_preprocessing import prepare_and_preprocess_data
from modeling.model_training import train_models, save_best_model_info
from modeling.model_evaluation import evaluate_model, compare_models
from modeling.model_persistence import save_model


def main():
    """Главная функция обучения моделей"""

    # 1. Загружаем данные
    print("Loading data...")
    df = pd.read_csv("data/train_processed/final_ml_dataset.csv")
    print(f"Data shape: {df.shape}")

    # 2. Предобработка для ML
    print("Preprocessing for ML...")
    x_train, x_test, y_train, y_test, feature_names, preprocessor = prepare_and_preprocess_data(df)

    # 3. Обучаем модели
    print("Training models...")
    models = train_models(x_train, y_train)

    # 4. Оцениваем модели
    print("Evaluating models...")
    results = {}
    best_model_name = None
    best_accuracy = 0

    for name, model in models.items():
        metrics = evaluate_model(model, x_test, y_test, name)
        results[name] = metrics

        if metrics['accuracy'] > best_accuracy:
            best_accuracy = metrics['accuracy']
            best_model_name = name

    # 5. Сохраняем лучшую модель
    if best_model_name:
        print(f"Saving best model: {best_model_name}")
        best_model = models[best_model_name]
        model_path = save_model(best_model, preprocessor, f"BEST_{best_model_name}")

        # Сохраняем информацию о лучшей модели
        save_best_model_info(best_model_name, best_accuracy, model_path)

    # 6. Сравниваем модели
    comparison = compare_models(results)
    print("Model comparison completed!")

    return best_model_name


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default="data/train_processed/final_ml_dataset.csv", help='Input CSV file')
    args = parser.parse_args()

    main()