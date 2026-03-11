import lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GridSearchCV
import pandas as pd
import json
from datetime import datetime


def get_best_models():
    """Возвращает словарь с лучшими параметрами для каждой модели."""
    return {
        'LightGBM': {
            'model': lgb.LGBMClassifier(),
            'best_params': {'learning_rate': 0.1, 'max_depth': 7, 'n_estimators': 500, 'num_leaves': 20,
                            'reg_alpha': 0.1}
        },
        'RandomForest': {
            'model': RandomForestClassifier(),
            'best_params': {'max_depth': 11, 'min_samples_leaf': 1, 'min_samples_split': 2, 'n_estimators': 300}
        },
        'LogisticRegression': {
            'model': LogisticRegression(),
            'best_params': {'C': 100, 'penalty': 'l1', 'solver': 'liblinear'}
        },
        'MLP': {
            'model': MLPClassifier(),
            'best_params': {'activation': 'tanh', 'alpha': 0.001, 'hidden_layer_sizes': (50, 50),
                            'learning_rate': 'constant', 'solver': 'lbfgs'}
        }
    }


def train_models(x_train, y_train):
    """Обучает все модели с лучшими параметрами."""
    models = {}
    best_models = get_best_models()

    for name, model_info in best_models.items():
        print(f"Training {name}...")
        model = model_info['model']
        model.set_params(**model_info['best_params'])
        model.fit(x_train, y_train)
        models[name] = model
        print(f"{name} training completed!")

    return models


def hyperparameter_tuning(x_train, y_train, model_name='RandomForest', cv=3):
    """Поиск лучших параметров через GridSearch."""
    param_grids = {
        'RandomForest': {
            'n_estimators': [100, 200, 300],
            'max_depth': [5, 10, 15],
            'min_samples_split': [2, 5, 10]
        },
        'LightGBM': {
            'n_estimators': [100, 200, 300],
            'learning_rate': [0.01, 0.1, 0.2],
            'max_depth': [3, 5, 7]
        }
    }

    if model_name not in param_grids:
        print(f"No parameter grid for {model_name}")
        return None

    model = get_best_models()[model_name]['model']
    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grids[model_name],
        cv=cv,
        scoring='accuracy',
        n_jobs=-1,
        verbose=1
    )

    print(f"GridSearch for {model_name}...")
    grid_search.fit(x_train, y_train)

    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best score: {grid_search.best_score_:.4f}")

    return grid_search.best_estimator_


def save_best_model_info(best_model_name, best_accuracy, model_path):
    """Сохраняет информацию о лучшей модели в JSON файл."""
    best_model_info = {
        'model_name': best_model_name,
        'model_path': model_path,
        'accuracy': best_accuracy,
        'timestamp': datetime.now().strftime('%Y%m%d_%H%M%S')
    }

    with open('best_model_info.json', 'w') as f:
        json.dump(best_model_info, f, indent=2)

    print(f" Best model info saved to best_model_info.json")