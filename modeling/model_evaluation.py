import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, \
    classification_report


def evaluate_model(model, x_test, y_test, model_name="Model"):
    """
    Оценивает модель и выводит метрики.

    Args:
        model: Обученная модель
        x_test: Тестовые features
        y_test: Тестовые target
        model_name: Название модели для вывода
    """
    y_pred = model.predict(x_test)
    y_pred_proba = model.predict_proba(x_test) if hasattr(model, "predict_proba") else None

    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

    print(f"\n{'=' * 50}")
    print(f"{model_name} Evaluation")
    print(f"{'=' * 50}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision (weighted): {precision:.4f}")
    print(f"Recall (weighted): {recall:.4f}")
    print(f"F1-score (weighted): {f1:.4f}")

    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred, normalize='true')
    class_names = np.unique(y_test)

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(f'Confusion Matrix - {model_name}')
    plt.tight_layout()
    plt.show()

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }


def compare_models(results_dict):
    """
    Сравнивает результаты разных моделей.

    Args:
        results_dict: Словарь с результатами {model_name: metrics}
    """
    comparison_df = pd.DataFrame.from_dict(results_dict, orient='index')
    comparison_df = comparison_df.sort_values('accuracy', ascending=False)

    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)
    print(comparison_df.round(4))

    # Plot comparison
    plt.figure(figsize=(12, 6))
    comparison_df[['accuracy', 'precision', 'recall', 'f1']].plot(kind='bar')
    plt.title('Model Comparison Metrics')
    plt.ylabel('Score')
    plt.xticks(rotation=45)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.show()

    return comparison_df