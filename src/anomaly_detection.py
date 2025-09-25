from src.data_loader import load_all_logs
from src.data_preprocessing import preprocess_pipeline
from src.isolation_forest import train_isolation_forest, predict_anomalies
from src.hybrid_detection import hybrid_anomaly_detection

def run_isolation_forest_pipeline(data_folder, feature_columns, contamination=0.01):
    """
    Runs the complete pipeline for Isolation Forest anomaly detection.
    """
    df = load_all_logs(data_folder)
    df = preprocess_pipeline(df)

    X = df[feature_columns]

    model = train_isolation_forest(X, contamination=contamination)
    preds, scores = predict_anomalies(model, X, batch_size=10000)

    df['anomaly_label_iso'] = preds
    df['anomaly_score_iso'] = scores

    return df

def run_hybrid_pipeline(data_folder, feature_columns, contamination=0.01, zscore_threshold=3.0):
    """
    Runs the complete pipeline for Hybrid anomaly detection (Isolation Forest + Z-Score).
    """
    df = load_all_logs(data_folder)
    df = preprocess_pipeline(df)

    X = df[feature_columns]

    model = train_isolation_forest(X, contamination=contamination)
    preds, scores = predict_anomalies(model, X)

    df['anomaly_label_iso'] = preds
    df['anomaly_score_iso'] = scores

    hybrid_labels = hybrid_anomaly_detection(df, feature_columns, scores, zscore_threshold=zscore_threshold)
    df['anomaly_label_hybrid'] = hybrid_labels

    return df
