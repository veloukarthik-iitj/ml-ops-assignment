# train.py
import argparse
import os
from misc import load_boston_from_web, load_data_from_df, train_test_split_data, preprocess_fit_transform, train_model, evaluate_model, save_model
from sklearn.tree import DecisionTreeRegressor
import numpy as np

def main(args):
    # 1. Load data
    df = load_boston_from_web()
    X, y = load_data_from_df(df, target_col='MEDV')

    # 2. Split
    X_train, X_test, y_train, y_test = train_test_split_data(X, y, test_size=args.test_size, random_state=args.random_state)

    # 3. Preprocess
    X_train_scaled, X_test_scaled, scaler = preprocess_fit_transform(X_train, X_test)

    # 4. Train
    model = DecisionTreeRegressor(random_state=args.random_state, max_depth=args.max_depth)
    model = train_model(model, X_train_scaled, y_train)

    # 5. Evaluate
    metrics = evaluate_model(model, X_test_scaled, y_test)
    print(f"DecisionTreeRegressor MSE: {metrics['mse']}")

    # 6. Save model & scaler
    os.makedirs(args.output_dir, exist_ok=True)
    save_model(model, os.path.join(args.output_dir, 'decision_tree.joblib'))
    save_model(scaler, os.path.join(args.output_dir, 'scaler.joblib'))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--random_state", type=int, default=42)
    parser.add_argument("--max_depth", type=int, default=None)
    parser.add_argument("--output_dir", type=str, default="artifacts")
    args = parser.parse_args()
    main(args)
