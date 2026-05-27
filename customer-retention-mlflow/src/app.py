"""FastAPI web UI and API for Customer Retention Prediction."""

import mlflow
import mlflow.sklearn
from fastapi import FastAPI, Form
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.preprocessing import preprocess_single_customer, prediction_label

app = FastAPI(title="Customer Retention Prediction")


class CustomerData(BaseModel):
    customer_name: str = Field(..., example="Rohit Krishnan")
    tenure: int = Field(..., example=5)
    monthly_charges: float = Field(..., example=999)
    total_charges: float = Field(..., example=4995)
    contract_type: str = Field(..., example="Monthly")
    complaints: int = Field(..., example=5)


def load_latest_model(experiment_name: str = "Customer Retention Prediction"):
    """Load the latest MLflow model from the selected experiment."""
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise RuntimeError("Experiment not found. Run: python src/train.py")

    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["start_time DESC"],
        max_results=1,
    )
    if runs.empty:
        raise RuntimeError("No MLflow runs found. Run: python src/train.py")

    run_id = runs.iloc[0]["run_id"]
    model_uri = f"runs:/{run_id}/model"
    model = mlflow.sklearn.load_model(model_uri)
    return model, run_id


def build_prediction(customer: dict):
    """Prepare input, run model prediction, and return readable output."""
    model, run_id = load_latest_model()
    input_data = preprocess_single_customer(customer)

    prediction = int(model.predict(input_data)[0])
    confidence = None
    if hasattr(model, "predict_proba"):
        confidence = float(model.predict_proba(input_data)[0][prediction])

    return {
        "customer_name": customer["customer_name"],
        "prediction": prediction,
        "retention_status": "Yes" if prediction == 1 else "No",
        "result": prediction_label(prediction),
        "confidence": round(confidence, 4) if confidence is not None else None,
        "mlflow_run_id": run_id,
    }


@app.get("/", response_class=HTMLResponse)
def home():
    """Browser UI form."""
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Customer Retention Prediction</title>
        <style>
            body {
                font-family: Arial, sans-serif;
                background: #f4f6f8;
                margin: 0;
                padding: 40px;
            }
            .container {
                max-width: 560px;
                margin: auto;
                background: white;
                padding: 30px;
                border-radius: 14px;
                box-shadow: 0 4px 14px rgba(0,0,0,0.12);
            }
            h1 {
                text-align: center;
                color: #111827;
                margin-bottom: 8px;
            }
            .subtitle {
                text-align: center;
                color: #6b7280;
                margin-bottom: 28px;
            }
            label {
                display: block;
                margin-top: 15px;
                font-weight: bold;
                color: #374151;
            }
            input, select {
                width: 100%;
                padding: 11px;
                margin-top: 6px;
                border: 1px solid #d1d5db;
                border-radius: 8px;
                box-sizing: border-box;
                font-size: 15px;
            }
            button {
                width: 100%;
                margin-top: 24px;
                padding: 13px;
                background: #2563eb;
                color: white;
                border: none;
                border-radius: 8px;
                font-size: 16px;
                font-weight: bold;
                cursor: pointer;
            }
            button:hover { background: #1d4ed8; }
            .hint {
                margin-top: 20px;
                background: #eff6ff;
                color: #1e40af;
                padding: 12px;
                border-radius: 8px;
                font-size: 14px;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Customer Retention Prediction</h1>
            <p class="subtitle">Enter customer details and predict retention status.</p>

            <form action="/predict-ui" method="post">
                <label>Customer Name</label>
                <input type="text" name="customer_name" value="Rohit Krishnan" required>

                <label>Tenure</label>
                <input type="number" name="tenure" value="5" min="0" required>

                <label>Monthly Charges</label>
                <input type="number" step="0.01" name="monthly_charges" value="999" min="0" required>

                <label>Total Charges</label>
                <input type="number" step="0.01" name="total_charges" value="4995" min="0" required>

                <label>Contract Type</label>
                <select name="contract_type" required>
                    <option value="Monthly">Monthly</option>
                    <option value="Yearly">Yearly</option>
                    <option value="Two year">Two year</option>
                </select>

                <label>Complaints</label>
                <input type="number" name="complaints" value="5" min="0" required>

                <button type="submit">Predict Retention Status</button>
            </form>

            <div class="hint">
                Tip: Run <strong>python src/train.py</strong> once before using this UI, because the UI loads the latest model from MLflow.
            </div>
        </div>
    </body>
    </html>
    """


@app.post("/predict-ui", response_class=HTMLResponse)
def predict_ui(
    customer_name: str = Form(...),
    tenure: int = Form(...),
    monthly_charges: float = Form(...),
    total_charges: float = Form(...),
    contract_type: str = Form(...),
    complaints: int = Form(...),
):
    """Prediction result page for browser form."""
    customer = {
        "customer_name": customer_name,
        "tenure": tenure,
        "monthly_charges": monthly_charges,
        "total_charges": total_charges,
        "contract_type": contract_type,
        "complaints": complaints,
    }

    try:
        output = build_prediction(customer)
        status = output["retention_status"]
        result = output["result"]
        confidence = output["confidence"]
        run_id = output["mlflow_run_id"]
        color = "#16a34a" if status == "Yes" else "#dc2626"
        confidence_text = f"{confidence * 100:.2f}%" if confidence is not None else "Not available"
    except Exception as error:
        status = "Error"
        result = str(error)
        confidence_text = "Not available"
        run_id = "Not available"
        color = "#dc2626"

    return f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Prediction Result</title>
        <style>
            body {{
                font-family: Arial, sans-serif;
                background: #f4f6f8;
                margin: 0;
                padding: 40px;
            }}
            .container {{
                max-width: 560px;
                margin: auto;
                background: white;
                padding: 30px;
                border-radius: 14px;
                box-shadow: 0 4px 14px rgba(0,0,0,0.12);
                text-align: center;
            }}
            h1 {{ color: #111827; }}
            .status {{
                font-size: 34px;
                font-weight: bold;
                color: {color};
                margin: 18px 0 8px;
            }}
            .result {{
                font-size: 18px;
                color: #374151;
                margin-bottom: 18px;
            }}
            .details {{
                text-align: left;
                background: #f9fafb;
                padding: 16px;
                border-radius: 10px;
                margin-top: 20px;
                color: #374151;
                line-height: 1.7;
            }}
            a {{
                display: inline-block;
                margin-top: 24px;
                text-decoration: none;
                background: #2563eb;
                color: white;
                padding: 11px 18px;
                border-radius: 8px;
                font-weight: bold;
            }}
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Prediction Result</h1>
            <p><strong>Customer:</strong> {customer_name}</p>
            <div class="status">Retention Status: {status}</div>
            <div class="result">{result}</div>

            <div class="details">
                <strong>Confidence:</strong> {confidence_text}<br>
                <strong>MLflow Run ID:</strong> {run_id}<br>
                <strong>Meaning:</strong> Yes = likely to continue, No = likely to leave
            </div>

            <a href="/">Predict Another Customer</a>
        </div>
    </body>
    </html>
    """


@app.post("/predict")
def predict(data: CustomerData):
    """JSON API prediction endpoint for Swagger/Postman."""
    return build_prediction(data.model_dump())
