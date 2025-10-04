# ML Ops Assignment 1 - House Price Prediction

Repository for assignment to implement DecisionTreeRegressor and KernelRidge models for Boston Housing dataset.

## Files
- `misc.py` : generic utility functions (data loading, preprocessing, training, evaluation)
- `train.py` : trains DecisionTreeRegressor and prints MSE
- `train2.py`: trains KernelRidge and prints MSE
- `.github/workflows/ci.yml` : GitHub Actions workflow triggered on push
- `requirements.txt` : python dependencies

## How to run locally
1. Create conda env (recommended) and install requirements:
   ```bash
   conda create -n mlops python=3.10 -y
   conda activate mlops
   pip install -r requirements.txt
