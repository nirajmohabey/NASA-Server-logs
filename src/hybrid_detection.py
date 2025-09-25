import numpy as np
import pandas as pd

def compute_z_scores(df, feature_columns):
    """
    Computes z-scores for selected numeric features.

    Args:
        df (pd.DataFrame): DataFrame containing the features.
        feature_columns (list): List of columns to compute z-scores for.

    Returns:
        pd.DataFrame: DataFrame containing z-scores for each feature.
    """
    z_scores = pd.DataFrame()
    for feature in feature_columns:
        mean = df[feature].mean()
        std = df[feature].std()
        z_scores[feature + '_zscore'] = (df[feature] - mean) / std
    return z_scores

def detect_anomalies_by_zscore(z_scores_df, threshold=3.0):
    """
    Detect anomalies based on absolute z-score threshold.

    Args:
        z_scores_df (pd.DataFrame): DataFrame containing z-scores.
        threshold (float): Threshold for detecting anomalies.

    Returns:
        pd.Series: Series indicating anomalies (1 if anomaly, 0 if normal).
    """
    # Check if any feature exceeds threshold
    anomalies = (z_scores_df.abs() > threshold).any(axis=1).astype(int)
    return anomalies

def hybrid_anomaly_detection(df, feature_columns, isolation_forest_scores, zscore_threshold=3.0):
    """
    Combines Isolation Forest scores and Z-Score anomaly detection.

    Args:
        df (pd.DataFrame): Original DataFrame (after preprocessing).
        feature_columns (list): Feature columns to compute z-scores.
        isolation_forest_scores (pd.Series): Scores from Isolation Forest.
        zscore_threshold (float): Threshold for z-score anomaly detection.

    Returns:
        pd.Series: Hybrid anomaly labels (1 = normal, -1 = anomaly).
    """
    # Compute z-scores
    z_scores_df = compute_z_scores(df, feature_columns)

    # Detect z-score based anomalies
    zscore_anomalies = detect_anomalies_by_zscore(z_scores_df, threshold=zscore_threshold)

    # Detect isolation forest based anomalies
    iso_anomalies = (isolation_forest_scores < 0).astype(int)  # Isolation Forest negative scores mean anomalies

    # Combine: If either model says anomaly, flag as anomaly
    hybrid_anomaly = ((zscore_anomalies == 1) | (iso_anomalies == 1)).astype(int)

    # Mapping: 1 -> -1 (anomaly), 0 -> 1 (normal) to match IsolationForest output
    hybrid_anomaly_label = hybrid_anomaly.apply(lambda x: -1 if x == 1 else 1)

    return hybrid_anomaly_label
