import json
from sklearn.metrics import classification_report, confusion_matrix

def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)

    report = classification_report(y_test, y_pred, output_dict=True)
    matrix = confusion_matrix(y_test, y_pred).tolist()

    results = {
        "classification_report": report,
        "confusion_matrix": matrix
    }

    with open("outputs/metrics/model_metrics.json", "w") as f:
        json.dump(results, f, indent=4)

    return results
