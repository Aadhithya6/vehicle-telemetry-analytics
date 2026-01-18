import shap
import numpy as np

def explain_prediction(model, X_sample, feature_names):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    explanation = dict(zip(feature_names, shap_values[1][0]))
    return explanation
