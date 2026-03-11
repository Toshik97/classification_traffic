import joblib
import pickle
from datetime import datetime
import os


def save_model(model, preprocessor, model_name, version="v1"):
    """
    Сохраняет модель и препроцессор.

    Args:
        model: Обученная модель
        preprocessor: Обученный препроцессор
        model_name: Название модели
        version: Версия модели
    """
    try:
        # Создаем папку для моделей
        models_dir = "saved_models"
        os.makedirs(models_dir, exist_ok=True)

        # Создаем подпапку для версии
        version_dir = f"{models_dir}/{version}"
        os.makedirs(version_dir, exist_ok=True)

        # Генерируем имя файла с timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{version_dir}/{model_name}_{timestamp}"

        # Сохраняем модель
        joblib.dump(model, f"{filename}_model.joblib")

        # Сохраняем препроцессор
        joblib.dump(preprocessor, f"{filename}_preprocessor.joblib")

        print(f"✓ Model saved to: {filename}_model.joblib")
        print(f"✓ Preprocessor saved to: {filename}_preprocessor.joblib")

        # Также сохраняем информацию о модели
        model_info = {
            'model_name': model_name,
            'timestamp': timestamp,
            'version': version,
            'accuracy': None  # Можно добавить метрики позже
        }

        with open(f"{filename}_info.pkl", 'wb') as f:
            pickle.dump(model_info, f)

        return filename

    except Exception as e:
        print(f"✗ Error saving model: {e}")
        return None


def load_model(model_path):
    """
    Загружает модель и препроцессор.
    """
    try:
        model = joblib.load(f"{model_path}_model.joblib")
        preprocessor = joblib.load(f"{model_path}_preprocessor.joblib")

        print(f"✓ Model loaded from: {model_path}_model.joblib")
        return model, preprocessor

    except Exception as e:
        print(f"✗ Error loading model: {e}")
        return None, None


def list_saved_models(version="v1"):
    """
    Показывает список сохраненных моделей.
    """
    models_dir = f"saved_models/{version}"
    if not os.path.exists(models_dir):
        print("No saved models found.")
        return []

    models = []
    for file in os.listdir(models_dir):
        if file.endswith("_model.joblib"):
            model_name = file.replace("_model.joblib", "")
            models.append(model_name)

    print("Saved models:")
    for model in models:
        print(f"  - {model}")

    return models