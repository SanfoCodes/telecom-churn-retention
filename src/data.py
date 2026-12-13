"""Download the customer file, tidy it, and split it."""
import urllib.request

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config

ADD_ONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]


def download():
    """Fetch the file once (about 1 MB). It is not stored in the repository."""
    config.RAW.mkdir(parents=True, exist_ok=True)
    if not config.DATA_FILE.exists():
        print("Downloading the dataset...")
        urllib.request.urlretrieve(config.SOURCE, config.DATA_FILE)


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per customer with readable, typed columns."""
    yes = lambda column: (raw[column] == "Yes").astype(int)
    df = pd.DataFrame({
        "customer_id": raw["customerID"],
        "churned": yes("Churn"),
        "tenure_months": raw["tenure"],
        "monthly_charge": raw["MonthlyCharges"],
        "contract": raw["Contract"],
        "internet": raw["InternetService"].replace({"No": "No internet"}),
        "payment_method": raw["PaymentMethod"].str.replace(" (automatic)", "", regex=False),
        "paperless_billing": yes("PaperlessBilling"),
        "phone_service": yes("PhoneService"),
        "multiple_lines": yes("MultipleLines"),
        "senior": raw["SeniorCitizen"].astype(int),
        "partner": yes("Partner"),
        "dependents": yes("Dependents"),
        "gender": raw["gender"],
    })
    names = {"OnlineSecurity": "online_security", "OnlineBackup": "online_backup", "DeviceProtection": "device_protection",
             "TechSupport": "tech_support", "StreamingTV": "streaming_tv", "StreamingMovies": "streaming_movies"}
    for column, name in names.items():
        df[name] = yes(column)     # "No internet service" counts as not having the add-on
    return df


def load() -> pd.DataFrame:
    download()
    return clean(pd.read_csv(config.DATA_FILE))


def split(df: pd.DataFrame):
    """Random 80/20 split that keeps the churn rate the same on both sides.

    The data is a single snapshot with no dates, so a split by time is not possible.
    """
    train, test = train_test_split(df, test_size=config.TEST_SIZE, stratify=df["churned"], random_state=config.SEED)
    return train.reset_index(drop=True), test.reset_index(drop=True)


def summary(df: pd.DataFrame) -> dict:
    return {
        "customers": int(len(df)),
        "churn_rate": round(float(df["churned"].mean()), 4),
        "median_tenure_months": float(df["tenure_months"].median()),
        "average_monthly_charge": round(float(df["monthly_charge"].mean()), 2),
        "average_monthly_charge_churned": round(float(df.loc[df["churned"] == 1, "monthly_charge"].mean()), 2),
        "average_monthly_charge_stayed": round(float(df.loc[df["churned"] == 0, "monthly_charge"].mean()), 2),
        "monthly_revenue_lost_to_churn": round(float(df.loc[df["churned"] == 1, "monthly_charge"].sum()), 0),
        "share_of_monthly_revenue_lost": round(float(df.loc[df["churned"] == 1, "monthly_charge"].sum() / df["monthly_charge"].sum()), 4),
    }
