import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from src.data_prep import get_processed_data
from src.config import MODEL_PATH, SCALER_PATH, COLS_PATH

def run_training_pipeline():
    print("Loading and balancing data...")
    X_train, X_test, y_train, y_test, scaler, feature_cols = get_processed_data()
    
    models = {
        "Logistic_Regression": LogisticRegression(),
        "Decision_Tree": DecisionTreeClassifier(random_state=42),
        "Random_Forest": RandomForestClassifier(random_state=42),
        "XGBoost": XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42, eval_metric='logloss')
    }

    production_model = None
    best_auc = 0.0

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)[:, 1]

        auc = roc_auc_score(y_test, probs)
        print(f"{name} AUC: {auc:.4f}")

        if auc > best_auc:
            best_auc = auc
            production_model = model

    print(f"\nDeploying best model to production...")
    joblib.dump(production_model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(feature_cols, COLS_PATH)
    print("Assets successfully saved.")

if __name__ == "__main__":
    run_training_pipeline()