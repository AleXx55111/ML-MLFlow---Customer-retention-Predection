"""Load the latest MLflow model and make a sample prediction."""

import mlflow
import mlflow.sklearn
from preprocessing import preprocess_single_customer, prediction_label


def load_latest_model(experiment_name: str = "Customer Retention Prediction"):
    """Load the latest logged model from the given MLflow experiment."""
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise RuntimeError("Experiment not found. Run python src/train.py first.")

    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["start_time DESC"],
        max_results=1,
    )
    if runs.empty:
        raise RuntimeError("No MLflow runs found. Run python src/train.py first.")

    run_id = runs.iloc[0]["run_id"]
    model_uri = f"runs:/{run_id}/model"
    return mlflow.sklearn.load_model(model_uri), run_id


if __name__ == "__main__":
    model, run_id = load_latest_model()

    customer = {
        "customer_name": "Rohit Krishnan",
        "tenure": 5,
        "monthly_charges": 999,
        "total_charges": 4995,
        "contract_type": "Monthly",
        "complaints": 5,
    }

    input_data = preprocess_single_customer(customer)
    prediction = int(model.predict(input_data)[0])
    probability = float(model.predict_proba(input_data)[0][prediction])

    output = {
        "customer_name": customer["customer_name"],
        "prediction": prediction,
        "retention_status": "Yes" if prediction == 1 else "No",
        "result": prediction_label(prediction),
        "confidence": round(probability, 4),
        "mlflow_run_id": run_id,
    }

    print(output)
