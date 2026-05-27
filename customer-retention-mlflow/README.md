# Customer Retention Prediction using MLflow

This is a beginner-friendly MLOps project that predicts whether a customer is likely to continue the service or leave the service.

The project uses:

- Python
- Pandas
- Scikit-learn
- MLflow
- FastAPI
- Browser-based HTML UI
- Jupyter Notebook

## Target column

The training CSV contains a target column named `retention_status`.

```text
retention_status = Yes  -> Customer is likely to continue the service
retention_status = No   -> Customer is likely to leave the service
```

`customer_name` is included only as an identifier. It is not used as a model input feature.

## Folder structure

```text
customer-retention-mlflow/
│
├── data/
│   └── retention.csv
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── data_cleaning.py
│   ├── preprocessing.py
│   ├── train_test.py
│   ├── model_training.py
│   ├── model_evaluation.py
│   ├── hyperparameter_tuning.py
│   ├── mlflow_tracking.py
│   ├── train.py
│   ├── predict.py
│   └── app.py
│
├── notebooks/
│   └── customer_retention_mlflow.ipynb
│
├── artifacts/
├── requirements.txt
├── conda.yaml
├── MLproject
└── README.md
```

## Step 1: Create and activate virtual environment

From the main project folder:

```bash
python -m venv venv
```

For Git Bash on Windows:

```bash
source venv/Scripts/activate
```

For Windows CMD:

```cmd
venv\Scripts\activate
```

For Mac/Linux:

```bash
source venv/bin/activate
```

## Step 2: Install requirements

```bash
pip install -r requirements.txt
```

## Step 3: Train the model

Run this from the main project folder, not from inside `src`:

```bash
python src/train.py
```

Optional tuned model:

```bash
python src/train.py --tune
```

## Step 4: Open MLflow UI

```bash
mlflow ui
```

Open:

```text
http://127.0.0.1:5000
```

In MLflow, you can see:

- Experiment name
- Run name
- Parameters
- Metrics
- Trained model
- Confusion matrix image
- ROC-AUC curve image

## Step 5: Run command-line prediction

```bash
python src/predict.py
```

Example output:

```text
{
  'customer_name': 'Rohit Krishnan',
  'prediction': 0,
  'retention_status': 'No',
  'result': 'Customer is likely to leave the service',
  'confidence': 0.9,
  'mlflow_run_id': '...'
}
```

## Step 6: Run browser UI

Start FastAPI:

```bash
uvicorn src.app:app --reload
```

Open this URL:

```text
http://127.0.0.1:8000
```

You will see a form where the user can enter:

- Customer name
- Tenure
- Monthly charges
- Total charges
- Contract type
- Complaints

Click **Predict Retention Status** to get `Yes` or `No` directly in the browser.

## Step 7: Swagger API docs

You can still use the API docs here:

```text
http://127.0.0.1:8000/docs
```

Use the endpoint:

```text
POST /predict
```

Example request:

```json
{
  "customer_name": "Rohit Krishnan",
  "tenure": 5,
  "monthly_charges": 999,
  "total_charges": 4995,
  "contract_type": "Monthly",
  "complaints": 5
}
```

## What MLflow is doing here

MLflow tracks the machine learning experiment. It stores:

- Model parameters
- Accuracy
- Precision
- Recall
- F1 score
- ROC-AUC score
- Trained model artifact
- Evaluation plots
- Run ID

This helps compare different models and load the latest trained model for prediction.

## What the model uses for prediction

The model uses:

```text
tenure
monthly_charges
total_charges
contract_type
complaints
```

The model does not use:

```text
customer_name
retention_status during prediction
```

During training, `retention_status` is the answer key. During prediction, the model predicts `retention_status` for new customer input.
