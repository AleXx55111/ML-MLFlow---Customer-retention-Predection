"""Preprocessing utilities for model training and prediction."""

import pandas as pd
from sklearn.preprocessing import LabelEncoder

TARGET_COLUMN = "retention_status"
ID_COLUMN = "customer_name"
CONTRACT_MAPPING = {
    "Monthly": 0,
    "Yearly": 1,
    "Two year": 2,
}
TARGET_MAPPING = {
    "No": 0,   # Not retained / likely to leave
    "Yes": 1,  # Retained / likely to continue
}
INVERSE_TARGET_MAPPING = {v: k for k, v in TARGET_MAPPING.items()}


def preprocess_training_data(data: pd.DataFrame):
    """Prepare features and target for training.

    customer_name is intentionally excluded from model features because it is only
    an identifier and should not influence predictions.
    """
    processed = data.copy()

    processed["contract_type"] = processed["contract_type"].map(CONTRACT_MAPPING)
    processed[TARGET_COLUMN] = processed[TARGET_COLUMN].map(TARGET_MAPPING)

    if processed["contract_type"].isna().any():
        raise ValueError("Unknown contract_type found in dataset.")
    if processed[TARGET_COLUMN].isna().any():
        raise ValueError("Unknown retention_status found in dataset.")

    X = processed.drop([ID_COLUMN, TARGET_COLUMN], axis=1)
    y = processed[TARGET_COLUMN]

    return X, y


def preprocess_single_customer(customer: dict) -> pd.DataFrame:
    """Convert one customer input dictionary into a model-ready DataFrame."""
    contract_type = customer.get("contract_type")
    if isinstance(contract_type, str):
        if contract_type not in CONTRACT_MAPPING:
            raise ValueError(f"Unknown contract_type: {contract_type}")
        contract_type = CONTRACT_MAPPING[contract_type]

    return pd.DataFrame([{
        "tenure": customer["tenure"],
        "monthly_charges": customer["monthly_charges"],
        "total_charges": customer["total_charges"],
        "contract_type": contract_type,
        "complaints": customer["complaints"],
    }])


def prediction_label(prediction: int) -> str:
    """Return a readable prediction message."""
    if prediction == 1:
        return "Customer is likely to continue the service"
    return "Customer is likely to leave the service"
