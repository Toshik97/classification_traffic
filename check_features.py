import pandas as pd

# Проверим какие признаки в обучающих данных
train_df = pd.read_csv("data/train_processed/final_ml_dataset.csv")
print("Обучающие данные - колонки:", list(train_df.columns))
print("Обучающие данные - форма:", train_df.shape)

# Проверим какие признаки в данных для предсказания
predict_df = pd.read_csv("data/predict_processed/final_ml_dataset.csv")
print("\nДанные для предсказания - колонки:", list(predict_df.columns))
print("Данные для предсказания - форма:", predict_df.shape)

# Какие колонки отсутствуют?
missing_cols = set(train_df.columns) - set(predict_df.columns)
print(f"\nОтсутствующие колонки: {missing_cols}")
