# train2.py
import argparse
import os
from misc import load_boston_from_web, load_data_from_df, train_test_split_data, preprocess_fit_transform, train_model, evaluate_model, save_model
from sklearn.kernel_ridge import KernelRidge

def main(args):
    df = load_boston_from_web()
    X, y = load_data_from_df(df, target_col='MEDV')

    X_train, X_test, y_train, y_test = train_test_split_data(X, y, test_size=args.test_size, random_state=args.random_state)
    X_train_scaled, X_test_scaled, scaler = preprocess_fit_transform(X_train, X_test)

    model = KernelRidge(alpha=args.alpha, kernel=args.kernel)
    model = train_model(model, X_train_scaled, y_train)

    metrics = evaluate_model(model, X_test_scaled, y_test)
    print(f"KernelRidge MSE: {metrics['mse']}")

    os.makedirs(args.output_dir, exist_ok=True)
    save_model(model, os.path.join(args.output_dir, 'kernel_ridge.joblib'))
    save_model(scaler, os.path.join(args.output_dir, 'scaler.joblib'))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--random_state", type=int, default=42)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--kernel", type=str, default='rbf')
    parser.add_argument("--output_dir", type=str, default="artifacts")
    args = parser.parse_args()
    main(args)
