from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, classification_report

def evaluate_model(y_true, y_pred, model_name="Model"):
    """
    Evaluates a model's performance using precision, recall, and F1-score.

    Args:
        y_true (array-like): True labels.
        y_pred (array-like): Predicted labels.
        model_name (str): Name of the model (for printing).

    Returns:
        dict: Dictionary containing precision, recall, f1-score.
    """
    print(f"\nEvaluation Report for {model_name}:")
    print("-----------------------------------")
    print(classification_report(y_true, y_pred, target_names=["Normal", "Anomaly"]))
    
    precision = precision_score(y_true, y_pred, pos_label=-1)
    recall = recall_score(y_true, y_pred, pos_label=-1)
    f1 = f1_score(y_true, y_pred, pos_label=-1)
    
    print(f"Confusion Matrix:\n{confusion_matrix(y_true, y_pred)}")

    return {
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    }
