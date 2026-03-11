import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer


def prepare_and_preprocess_data(df, test_size=0.2, random_state=42):
    """
    Подготавливает и предобрабатывает данные для ML.

    Args:
        df (pd.DataFrame): Входной DataFrame
        test_size (float): Размер тестовой выборки
        random_state (int): Seed для воспроизводимости

    Returns:
        tuple: x_train, x_test, y_train, y_test, feature_names, preprocessor
    """
    # 1. Shuffle and Split (Stratified)
    df_shuffled = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    train_df, test_df = train_test_split(
        df_shuffled, test_size=test_size, random_state=random_state, stratify=df_shuffled['type']
    )

    # 2. Separate Features and Target
    x_train = train_df.drop(['type'], axis=1)
    x_test = test_df.drop(['type'], axis=1)
    y_train = train_df['type']
    y_test = test_df['type']

    # 3. Identify Numerical Features
    numerical_features = x_train.select_dtypes(include=np.number).columns.tolist()

    # 4. Define Preprocessing Pipelines
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    # 5. Create ColumnTransformer (только числовые признаки)
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numerical_features)
        ],
        remainder='drop'
    )

    # 6. Fit and Transform
    x_train = preprocessor.fit_transform(x_train)
    x_test = preprocessor.transform(x_test)

    # 7. Get Feature Names
    feature_names = preprocessor.get_feature_names_out()
    feature_names = [name.replace('num__', '') for name in feature_names]  # Упрощаем названия

    # 8. Convert to DataFrames
    x_train = pd.DataFrame(x_train, columns=feature_names)
    x_test = pd.DataFrame(x_test, columns=feature_names)

    return x_train, x_test, y_train, y_test, feature_names, preprocessor