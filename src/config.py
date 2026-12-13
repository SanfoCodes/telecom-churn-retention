"""Settings shared by every step."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
DATA_FILE = RAW / "Telco-Customer-Churn.csv"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

# IBM's sample dataset, from IBM's own GitHub repository.
SOURCE = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"

SEED = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# Retention campaign assumptions. These are assumptions, not facts from the data.
OFFER_COST = 50.0        # dollars: what one retention offer costs the company, whoever receives it
SAVE_RATE = 0.30         # share of customers who were going to leave and stay because of the offer
VALUE_MONTHS = 12        # a saved customer is valued at this many months of their monthly charge

# Other values to try, to see how much the answer depends on the assumptions.
SAVE_RATES_TO_TRY = [0.10, 0.20, 0.30, 0.50]
OFFER_COSTS_TO_TRY = [25.0, 50.0, 100.0]
