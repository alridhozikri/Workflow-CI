import os 
import pandas as pd
import argparse
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

def execute_logging(args, X_train, y_train, X_test, y_test):
    """Fungsi pembantu untuk mencatat parameter, metrik, dan model ke MLflow"""
    mlflow.log_param("n_estimators", args.n_estimators)
    mlflow.log_param("max_depth", args.max_depth)

    # Train Model
    model = RandomForestClassifier(n_estimators=args.n_estimators, max_depth=args.max_depth, random_state=42)
    model.fit(X_train, y_train)

    # Prediksi dan Evaluasi
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    # Log Metrics
    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("f1_score", f1)

    # Log Model
    mlflow.sklearn.log_model(model, "ci_automated_model")

    print(f"\n[CI SUCCESS] Model re-training sukses! n_estimators={args.n_estimators}, max_depth={args.max_depth}")

def train_workflow_ci():
    # Mengambil parameter input dinamis dari trigger CI
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_estimators", type=int, default=100)
    parser.add_argument("--max_depth", type=int, default=10)
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))

    # Load Dataset
    data_path = os.path.join(base_dir, 'ecommerce_cleaned.csv')
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset tidak ditemukan di path: {data_path}")
    
    df = pd.read_csv(data_path)
    X = df.drop(columns=['Revenue'])
    y = df['Revenue']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # KUNCI PERBAIKAN: Deteksi Environment Variable dari MLflow CLI
    is_mlflow_run = "MLFLOW_RUN_ID" in os.environ

    if is_mlflow_run:
        # Jika dijalankan lewat 'mlflow run .', gunakan run yang sudah disediakan CLI tanpa mengubah URI database
        with mlflow.start_run():
            execute_logging(args, X_train, y_train, X_test, y_test)
    else:
        # Jika dijalankan manual lewat 'python modelling.py', baru kunci ke database lokal
        mlflow.set_tracking_uri(f"sqlite:///{os.path.join(base_dir, 'mlflow.db')}")
        mlflow.set_experiment("ECommerce_Prediction_Al_Ridho_Zikri")
        with mlflow.start_run(run_name="CI_Automated_Retraining"):
            execute_logging(args, X_train, y_train, X_test, y_test)

if __name__ == "__main__":
    train_workflow_ci()