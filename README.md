# Enterprise Customer Churn Prediction AI

An end-to-end Machine Learning pipeline and interactive dashboard for predicting telecom customer churn. 

## Project Features
*   **EDA & Processing**: Handles missing values and scales numerical data.
*   **SMOTE**: Balances the dataset for accurate class predictions.
*   **Modeling**: Compares Logistic Regression, Decision Tree, Random Forest, and XGBoost.
*   **Explainability**: Uses SHAP to identify top churn factors.
*   **Dashboard**: Streamlit UI with Plotly visualizations and Glassmorphism CSS.
*   **Bonus Features**: MLflow tracking, FastAPI backend, and Docker deployment.

## How to Run
1. Install dependencies: `pip install -r requirements.txt`
2. Train the model: `python src/train.py`
3. Launch the dashboard: `streamlit run ui/app.py`