from src.data_loader import load_all_logs
from src.data_preprocessing import preprocess_pipeline
from src.anomaly_detection import run_isolation_forest_pipeline, run_hybrid_pipeline
from src.evaluate_models import evaluate_model

import pandas as pd
import os

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

def main():
    # 1. Paths and Settings
    data_folder = "data"
    output_model_folder = "outputs/model_outputs"
    output_metrics_folder = "outputs/metrics"
    output_plots_folder = "outputs/plots"
    os.makedirs(output_model_folder, exist_ok=True)
    os.makedirs(output_metrics_folder, exist_ok=True)
    os.makedirs(output_plots_folder, exist_ok=True)

    feature_columns = ['hour', 'dayofweek', 'month', 'url_length', 'response_class', 'is_file']
    contamination = 0.05   # expected fraction of anomalies
    zscore_threshold = 3.0 # for hybrid model

    # 2. Isolation Forest Pipeline
    print("\nRunning Isolation Forest Pipeline...")
    df_iso = run_isolation_forest_pipeline(data_folder, feature_columns, contamination=contamination)

    # --- EVALUATE Isolation Forest ---
    y_true_iso = [1] * len(df_iso)
    y_pred_iso = df_iso['anomaly_label_iso']
    metrics_iso = evaluate_model(y_true_iso, y_pred_iso, model_name="Isolation Forest")

    # --- SAVE Isolation Forest Metrics and Outputs ---
    metrics_iso_path = os.path.join(output_metrics_folder, 'isolation_forest_metrics.csv')
    pd.DataFrame([metrics_iso]).to_csv(metrics_iso_path, index=False)
    print(f"Isolation Forest metrics saved to {metrics_iso_path}")

    iso_output_path = os.path.join(output_model_folder, 'isolation_forest_results.csv')
    df_iso.to_csv(iso_output_path, index=False)
    print(f"Isolation Forest results saved to {iso_output_path}")

    # 3. Hybrid Detection Pipeline
    print("\nRunning Hybrid Anomaly Detection Pipeline...")
    df_hybrid = run_hybrid_pipeline(data_folder, feature_columns, contamination=contamination, zscore_threshold=zscore_threshold)

    # --- EVALUATE Hybrid Model ---
    y_true_hybrid = [1] * len(df_hybrid)
    y_pred_hybrid = df_hybrid['anomaly_label_hybrid']
    metrics_hybrid = evaluate_model(y_true_hybrid, y_pred_hybrid, model_name="Hybrid Model")

    # --- SAVE Hybrid Metrics and Outputs ---
    metrics_hybrid_path = os.path.join(output_metrics_folder, 'hybrid_model_metrics.csv')
    pd.DataFrame([metrics_hybrid]).to_csv(metrics_hybrid_path, index=False)
    print(f"Hybrid model metrics saved to {metrics_hybrid_path}")

    hybrid_output_path = os.path.join(output_model_folder, 'hybrid_model_results.csv')
    df_hybrid.to_csv(hybrid_output_path, index=False)
    print(f"Hybrid model results saved to {hybrid_output_path}")

    print("\nModel pipelines completed successfully!")

    # 4. Run EDA Notebook
    run_eda_notebook()

def run_eda_notebook():
    print("\nRunning EDA Notebook...")
    eda_path = "notebooks/EDA.ipynb"

    try:
        with open(eda_path) as f:
            nb = nbformat.read(f, as_version=4)

        ep = ExecutePreprocessor(timeout=600, kernel_name='python3')
        ep.preprocess(nb, {'metadata': {'path': 'notebooks/'}})
        print("EDA Notebook executed and plots saved successfully.")
    except Exception as e:
        print("Error running EDA Notebook:", e)

if __name__ == "__main__":
    main()