import joblib
import pandas as pd
import numpy as np
import shap
import os
from src.config import MODEL_PATH, SCALER_PATH, COLS_PATH

class InferenceEngine:
    def __init__(self):
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model file missing! Expected it at: {MODEL_PATH}")
            
        self.model = joblib.load(MODEL_PATH)
        self.scaler = joblib.load(SCALER_PATH)
        self.feature_cols = joblib.load(COLS_PATH)
        self.explainer = shap.TreeExplainer(self.model)

    def predict_churn(self, user_inputs):
        input_data = {col: 0 for col in self.feature_cols}
        input_data['tenure'] = user_inputs['tenure']
        input_data['MonthlyCharges'] = user_inputs['monthly_charges']
        input_data['TotalCharges'] = user_inputs['tenure'] * user_inputs['monthly_charges']
        
        for key, val in user_inputs.items():
            if f"{key}_{val}" in input_data:
                input_data[f"{key}_{val}"] = 1

        df = pd.DataFrame([input_data])
        scaled_df = self.scaler.transform(df)

        prob = self.model.predict_proba(scaled_df)[0][1]
        prediction = "High Churn Risk" if prob >= 0.5 else "Low Churn Risk"

        shap_values = self.explainer.shap_values(scaled_df)
        feature_impacts = np.abs(shap_values[0])
        top_indices = np.argsort(feature_impacts)[::-1]
        
        top_factors = []
        for idx in top_indices:
            clean_name = self.feature_cols[idx].split('_')[0].replace('MonthlyCharges', 'Monthly Charges')
            if clean_name not in top_factors:
                top_factors.append(clean_name)
            if len(top_factors) == 3:
                break

        return prob, prediction, top_factors