from sklearn.ensemble import IsolationForest
import pandas as pd
import numpy as np
import sys
import os
from tqdm import tqdm

# Import
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.data_loader import load_all_logs
from src.data_preprocessing import preprocess_pipeline

def train_isolation_forest(X, contamination=0.01, random_state=42):
    """
    Trains an Isolation Forest model on the input feature matrix.

    Args:
        X (pd.DataFrame or np.ndarray): Feature matrix for training.
        contamination (float): Approximate proportion of outliers/anomalies.
        random_state (int): Random seed for reproducibility.

    Returns:
        model (IsolationForest): Trained Isolation Forest model.
    """
    model = IsolationForest(
        n_estimators=100,
        max_samples='auto',
        contamination=contamination,
        random_state=random_state,
        verbose=1
    )
    model.fit(X)
    return model


def predict_anomalies(model, X, batch_size=10000):
    """
    Predicts anomalies using the trained Isolation Forest model, in batches.
    """
    n_samples = X.shape[0]
    preds = []
    scores = []

    print(f"\nPredicting {n_samples} rows in batches of {batch_size}...")

    for i in tqdm(range(0, n_samples, batch_size), desc="Batch Prediction Progress"):
        batch = X.iloc[i:i+batch_size]
        batch_preds = model.predict(batch)
        batch_scores = model.decision_function(batch)

        preds.extend(batch_preds)
        scores.extend(batch_scores)

    return np.array(preds), np.array(scores)


