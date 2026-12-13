"""Small checks on the building blocks. They use made-up data, so they run without the download."""
import numpy as np
import pandas as pd
import pytest

from src import config, data, features, metrics, models


def _raw(n=600, seed=0):
    """Made-up customers in the layout of the source file. Month-to-month customers churn far more."""
    rng = np.random.default_rng(seed)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n)
    churn = rng.uniform(size=n) < np.where(contract == "Month-to-month", 0.6, 0.05)
    yes_no = lambda: rng.choice(["Yes", "No"], n)
    return pd.DataFrame({
        "customerID": [f"C{i}" for i in range(n)], "gender": rng.choice(["Female", "Male"], n), "SeniorCitizen": rng.integers(0, 2, n),
        "Partner": yes_no(), "Dependents": yes_no(), "tenure": rng.integers(0, 73, n), "PhoneService": yes_no(),
        "MultipleLines": rng.choice(["Yes", "No", "No phone service"], n), "InternetService": rng.choice(["DSL", "Fiber optic", "No"], n),
        "OnlineSecurity": rng.choice(["Yes", "No", "No internet service"], n), "OnlineBackup": yes_no(), "DeviceProtection": yes_no(),
        "TechSupport": yes_no(), "StreamingTV": yes_no(), "StreamingMovies": yes_no(), "Contract": contract, "PaperlessBilling": yes_no(),
        "PaymentMethod": rng.choice(["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"], n),
        "MonthlyCharges": rng.uniform(20, 110, n).round(2), "TotalCharges": "0", "Churn": np.where(churn, "Yes", "No"),
    })


def test_clean_turns_text_into_flags():
    df = data.clean(_raw())
    assert set(df["churned"].unique()) <= {0, 1}
    assert set(df["online_security"].unique()) <= {0, 1}          # "No internet service" becomes 0
    assert set(df["payment_method"].unique()) == {"Electronic check", "Mailed check", "Bank transfer", "Credit card"}
    assert "No internet" in set(df["internet"].unique())


def test_split_keeps_the_churn_rate_and_every_customer():
    df = data.clean(_raw(2000))
    train, test = data.split(df)
    assert len(train) + len(test) == len(df)
    assert set(train["customer_id"]).isdisjoint(test["customer_id"])
    assert train["churned"].mean() == pytest.approx(test["churned"].mean(), abs=0.01)


def test_features_leave_out_gender_and_charge_and_base_levels():
    X = features.build(data.clean(_raw()))
    joined = " ".join(X.columns)
    assert "gender" not in joined and "monthly_charge" not in joined
    for _, base, _ in features.CATEGORIES:
        assert base not in joined                              # the base level has no column of its own
    assert X.isin([0.0, 1.0]).all().all()


def test_tenure_bands():
    bands = features.tenure_band(pd.Series([0, 6, 7, 12, 13, 48, 49, 72]))
    assert bands.tolist() == ["0-6 months", "0-6 months", "7-12 months", "7-12 months", "13-24 months", "25-48 months", "Over 48 months", "Over 48 months"]


def test_model_finds_the_contract_effect():
    df = data.clean(_raw(3000))
    X, y = features.build(df), df["churned"].to_numpy()
    model = models.logistic().fit(X, y)
    odds = models.odds_ratios(model, X.columns).set_index("feature")["odds_ratio"]
    assert odds["Contract: Two year"] < 0.2 and odds["Contract: One year"] < 0.2
    oof = models.out_of_fold(models.logistic(), X, y)
    assert len(oof) == len(y) and metrics.scores(y, oof)["roc_auc"] > 0.75


def test_offer_rule_matches_a_hand_calculation():
    # gain = p x 0.30 x 12 x charge. With charge 100: p=0.2 -> 72 > 50 (offer); p=0.1 -> 36 < 50 (no offer).
    decision = metrics.worth_an_offer(np.array([0.2, 0.1]), np.array([100.0, 100.0]), save_rate=0.30, offer_cost=50.0)
    assert decision.tolist() == [True, False]
    # A cheap plan needs a much higher risk to be worth the same offer.
    assert not metrics.worth_an_offer(np.array([0.5]), np.array([20.0]), save_rate=0.30, offer_cost=50.0)[0]


def test_campaign_profit_matches_a_hand_calculation():
    y = np.array([1, 1, 0, 0])
    charge = np.array([100.0, 50.0, 80.0, 80.0])
    targeted = np.array([True, False, True, False])
    result = metrics.campaign_profit(y, charge, targeted, save_rate=0.5, offer_cost=40.0)
    assert result["customers_targeted"] == 2 and result["churners_targeted"] == 1
    assert result["revenue_saved"] == 0.5 * 12 * 100
    assert result["profit"] == 600 - 80


def test_top_share_and_deciles():
    score = np.linspace(0, 1, 100)
    assert metrics.top_share(score, 0.2).sum() == 20 and metrics.top_share(score, 0.2)[-20:].all()
    table = metrics.decile_table((score > 0.5).astype(int), score)
    assert len(table) == 10 and table.loc[0, "actual"] == 1.0 and table["cumulative_share_of_churners"].iloc[-1] == 1.0
