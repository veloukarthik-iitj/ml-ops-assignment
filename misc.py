# misc.py
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
import joblib
from typing import Tuple, Any, Dict

def load_boston_from_web() -> pd.DataFrame:
    """
    Loads the original boston dataset from http://lib.stat.cmu.edu/datasets/boston
    and returns a DataFrame with MEDV as target. Matches instructions in the assignment.
    """
    data_url = "http://lib.stat.cmu.edu/datasets/boston"
    raw_df = pd.read_csv(data_url, sep="\s+", skiprows=22, header=None)
    data = np.hstack([raw_df.values[::2, :], raw_df.values[1::2, :2]])
    target = raw_df.values[1::2, 2]
    feature_names = [
        'CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE',
        'DIS', 'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT'
    ]
    df = pd.DataFrame(data, columns=feature_names)
    df['MEDV'] = target
    return df

def load_data_from_df(df: pd.DataFrame, target_col: str = 'MEDV') -> Tuple[pd.DataFrame, pd.Series]:
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y

def train_test_split_data(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, random_state: int = 42):
    return train_test_split(X, y, test_size=test_size, random_state=random_state)

def preprocess_fit_transform(X_train: pd.DataFrame, X_test: pd.DataFrame, scaler: Any = None):
    """
    Standard scaling. Returns transformed X_train, X_test and the fitted scaler.
    """
    if scaler is None:
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
    else:
        X_train_scaled = scaler.fit_transform(X_train)  # allow passing custom scaler type
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler

def train_model(model: Any, X_train: np.ndarray, y_train: np.ndarray):
    model.fit(X_train, y_train)
    return model

def evaluate_model(model: Any, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
    preds = model.predict(X_test)
    mse = mean_squared_error(y_test, preds)
    return {"mse": mse}

def save_model(model: Any, path: str):
    joblib.dump(model, path)

def load_model(path: str):
    return joblib.load(path)
