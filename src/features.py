"""Model inputs: yes/no columns for everything, so each coefficient reads as "compared with the base customer".

The base customer is in their first six months, on a month-to-month contract, with DSL internet,
paying by bank transfer, with no add-ons.
"""
import pandas as pd

TENURE_BINS = [-1, 6, 12, 24, 48, 1000]
TENURE_LABELS = ["0-6 months", "7-12 months", "13-24 months", "25-48 months", "Over 48 months"]

ADD_ONS = ["online_security", "online_backup", "device_protection", "tech_support", "streaming_tv", "streaming_movies"]
YES_NO = ["paperless_billing", "phone_service", "multiple_lines", "senior", "partner", "dependents"] + ADD_ONS

# (column, base level, other levels)
CATEGORIES = [
    ("tenure_band", "0-6 months", TENURE_LABELS[1:]),
    ("contract", "Month-to-month", ["One year", "Two year"]),
    ("internet", "DSL", ["Fiber optic", "No internet"]),
    ("payment_method", "Bank transfer", ["Credit card", "Electronic check", "Mailed check"]),
]

# Left out on purpose:
#   gender          - churn is the same for men and women, and it should not drive who gets an offer
#   monthly_charge  - 99.9% determined by the services the customer has, which are already in the model.
#                     Including both would split one effect across many columns and make none of them readable.
NOT_USED = ["gender", "monthly_charge"]

LABELS = {
    "paperless_billing": "Paperless billing", "phone_service": "Has phone service", "multiple_lines": "Multiple phone lines",
    "senior": "Senior citizen", "partner": "Has a partner", "dependents": "Has dependents",
    "online_security": "Online security add-on", "online_backup": "Online backup add-on", "device_protection": "Device protection add-on",
    "tech_support": "Tech support add-on", "streaming_tv": "Streaming TV", "streaming_movies": "Streaming movies",
    "tenure_band": "Tenure", "contract": "Contract", "internet": "Internet", "payment_method": "Pays by",
}


def tenure_band(months: pd.Series) -> pd.Series:
    return pd.cut(months, TENURE_BINS, labels=TENURE_LABELS).astype(str)


def build(df: pd.DataFrame) -> pd.DataFrame:
    X = df[YES_NO].astype(float).copy()
    values = df.assign(tenure_band=tenure_band(df["tenure_months"]))
    for column, _, levels in CATEGORIES:
        for level in levels:
            X[f"{column}: {level}"] = (values[column] == level).astype(float)
    return X


def label(column: str) -> str:
    """A readable name for a model column."""
    if ": " in column:
        name, level = column.split(": ", 1)
        return f"{LABELS[name]}: {level}"
    return LABELS[column]
