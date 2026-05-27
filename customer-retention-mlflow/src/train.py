"""Train Customer Retention Prediction model and log results to MLflow."""

import argparse
from pathlib import Path

from data_loader import load_data
from data_cleaning import clean_data
from preprocessing import preprocess_training_data
from train_test import split_data
from model_training import train_random_forest
from model_evaluation import evaluate_model, create_confusion_matrix_plot, create_roc_auc_plot
from hyperparameter_tuning import tune_random_forest
from mlflow_tracking import log_experiment


def main(tune: bool = False):
    data_path = Path("data/retention.csv")

    data = load_data(data_path)
    cleaned_data = clean_data(data)
    X, y = preprocess_training_data(cleaned_data)
    X_train, X_test, y_train, y_test = split_data(X, y)

    if tune:
        model, best_params = tune_random_forest(X_train, y_train)
        run_name = "tuned_random_forest"
        params = best_params
    else:
        model = train_random_forest(X_train, y_train, n_estimators=100, max_depth=5)
        run_name = "basic_random_forest"
        params = {
            "model_name": "RandomForestClassifier",
            "n_estimators": 100,
            "max_depth": 5,
        }

    metrics = evaluate_model(model, X_test, y_test)
    confusion_matrix_path = create_confusion_matrix_plot(model, X_test, y_test)
    roc_auc_path = create_roc_auc_plot(model, X_test, y_test)

    run_id = log_experiment(
        experiment_name="Customer Retention Prediction",
        run_name=run_name,
        model=model,
        metrics=metrics,
        params=params,
        artifact_paths=[confusion_matrix_path, roc_auc_path],
        tags={
            "project": "customer-retention-mlflow",
            "target": "retention_status",
            "framework": "scikit-learn",
        },
    )

    print("\nTraining completed successfully.")
    print("Metrics:", metrics)
    print("Use this run_id in predict.py or app.py if needed:", run_id)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tune", action="store_true", help="Run hyperparameter tuning before training.")
    args = parser.parse_args()
    main(tune=args.tune)
