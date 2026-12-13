"""Run the whole project: data -> model comparison -> final model -> retention campaign -> reports.

    python run_pipeline.py
"""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src import config, data, features, metrics, models, plots


def churn_by(df, column, order=None):
    table = df.groupby(column, observed=True)["churned"].agg(churn_rate="mean", customers="size")
    return table.loc[order] if order else table


def main():
    config.REPORTS.mkdir(exist_ok=True)

    # 1. Data
    df = data.load()
    results = {"data": data.summary(df)}
    train, test = data.split(df)
    X_train, X_test = features.build(train), features.build(test)
    y_train, y_test = train["churned"].to_numpy(), test["churned"].to_numpy()
    results["split"] = {"train": int(len(train)), "test": int(len(test)), "test_churners": int(y_test.sum())}

    # 2. What the raw data shows (training customers only)
    contract = churn_by(train, "contract", ["Month-to-month", "One year", "Two year"])
    tenure = churn_by(train.assign(band=features.tenure_band(train["tenure_months"])), "band", features.TENURE_LABELS)
    internet = churn_by(train, "internet", ["No internet", "DSL", "Fiber optic"])
    payment = churn_by(train, "payment_method")
    pd.concat([t.assign(factor=n).reset_index(names="level") for n, t in [("contract", contract), ("tenure", tenure), ("internet", internet), ("payment_method", payment), ("gender", churn_by(train, "gender")), ("senior", churn_by(train, "senior"))]]).round(4).to_csv(config.REPORTS / "churn_by_segment.csv", index=False)
    plots.rate_bars(list(contract.index), contract["churn_rate"], "Churn by contract type", "Contract", "01_churn_by_contract.png")
    plots.rate_bars(features.TENURE_LABELS, tenure["churn_rate"], "Churn by how long the customer has been with the company", "Tenure", "02_churn_by_tenure.png")
    plots.rate_bars(["No internet", "DSL", "Fiber optic"], internet["churn_rate"], "Churn by internet service", "Internet service", "03_churn_by_internet.png")

    # Why the monthly charge is not a model input
    services = features.build(train)[["phone_service", "multiple_lines"] + features.ADD_ONS + ["internet: Fiber optic", "internet: No internet"]]
    results["monthly_charge_explained_by_services_r2"] = round(float(LinearRegression().fit(services, train["monthly_charge"]).score(services, train["monthly_charge"])), 4)

    # 3. Compare the two models with 5-fold cross-validation on the training customers
    oof = {"logistic_regression": models.out_of_fold(models.logistic(), X_train, y_train), "gradient_boosting": models.out_of_fold(models.boosting(), X_train, y_train)}
    results["cross_validation"] = {name: metrics.scores(y_train, p) for name, p in oof.items()}

    # 4. Final model: logistic regression, fitted on all training customers
    model = models.logistic().fit(X_train, y_train)
    challenger = models.boosting().fit(X_train, y_train)
    p = model.predict_proba(X_test)[:, 1]
    results["test"] = {"logistic_regression": metrics.scores(y_test, p), "gradient_boosting": metrics.scores(y_test, challenger.predict_proba(X_test)[:, 1])}
    odds = models.odds_ratios(model, X_train.columns)
    odds.round(3).to_csv(config.REPORTS / "odds_ratios.csv", index=False)
    plots.odds(odds, "04_odds_ratios.png")

    deciles = metrics.decile_table(y_test, p)
    deciles.round(4).to_csv(config.REPORTS / "deciles.csv", index=False)
    plots.deciles(deciles, "05_predicted_vs_actual.png")
    plots.gains(deciles, "06_gains.png")
    results["test"]["top_decile_churn_rate"] = round(float(deciles.loc[0, "actual"]), 4)
    results["test"]["share_of_churners_in_top_2_deciles"] = round(float(deciles.loc[1, "cumulative_share_of_churners"]), 4)
    results["test"]["share_of_churners_in_top_3_deciles"] = round(float(deciles.loc[2, "cumulative_share_of_churners"]), 4)

    # 5. The retention campaign: who should get an offer?
    charge = test["monthly_charge"].to_numpy()
    everyone = np.ones(len(test), dtype=bool)
    month_to_month = (test["contract"] == "Month-to-month").to_numpy()
    rule = metrics.worth_an_offer(p, charge)
    campaigns = {
        "offer_to_everyone": metrics.campaign_profit(y_test, charge, everyone),
        "offer_to_all_month_to_month": metrics.campaign_profit(y_test, charge, month_to_month),
        "top_20pct_by_risk": metrics.campaign_profit(y_test, charge, metrics.top_share(p, 0.20)),
        "model_expected_value_rule": metrics.campaign_profit(y_test, charge, rule),
    }
    perfect = metrics.campaign_profit(y_test, charge, (y_test == 1) & (config.SAVE_RATE * config.VALUE_MONTHS * charge > config.OFFER_COST))
    results["campaign"] = {"assumptions": {"offer_cost": config.OFFER_COST, "save_rate": config.SAVE_RATE, "value_months": config.VALUE_MONTHS}, **campaigns, "perfect_foresight": perfect}
    pd.DataFrame(campaigns).T.to_csv(config.REPORTS / "campaigns.csv")
    plots.campaign_bars(["Offer to\neveryone", "All month-to-month\ncustomers", "Riskiest 20%", "Model:\nexpected value rule"], [c["profit"] for c in campaigns.values()], "08_campaign_comparison.png")

    shares = np.round(np.arange(0.02, 1.001, 0.02), 2)
    by_risk = metrics.profit_curve(y_test, charge, p, shares)
    by_value = metrics.profit_curve(y_test, charge, p * charge, shares)
    random_order = np.random.default_rng(config.SEED).uniform(size=len(test))
    by_random = metrics.profit_curve(y_test, charge, random_order, shares)
    by_risk.assign(profit_by_expected_value=by_value["profit"], profit_random=by_random["profit"]).rename(columns={"profit": "profit_by_risk"}).to_csv(config.REPORTS / "profit_curve.csv", index=False)
    best = by_value.loc[by_value["profit"].idxmax()]
    results["campaign"]["best_point_on_curve_in_hindsight"] = {"share_targeted": float(best["share_targeted"]), "profit": float(best["profit"])}
    plots.profit_curves([("Riskiest first, weighted by monthly charge", by_value, plots.BLUE), ("Riskiest first", by_risk, plots.ORANGE), ("Random order", by_random, plots.GREY)],
                        [("Rule's choice", campaigns["model_expected_value_rule"]["share_targeted"], campaigns["model_expected_value_rule"]["profit"])], "07_profit_curve.png")

    # 6. How much does the answer depend on the assumptions?
    rows = []
    for save_rate in config.SAVE_RATES_TO_TRY:
        for cost in config.OFFER_COSTS_TO_TRY:
            chosen = metrics.worth_an_offer(p, charge, save_rate, cost)
            outcome = metrics.campaign_profit(y_test, charge, chosen, save_rate, cost)
            rows.append({"save_rate": save_rate, "offer_cost": cost, "share_targeted": outcome["share_targeted"], "profit": outcome["profit"],
                         "profit_if_offered_to_everyone": metrics.campaign_profit(y_test, charge, everyone, save_rate, cost)["profit"]})
    sensitivity = pd.DataFrame(rows)
    sensitivity.to_csv(config.REPORTS / "sensitivity.csv", index=False)

    # 7. A check by group: gender is not an input, senior citizen is
    group_rows = []
    for column, names in [("gender", None), ("senior", {0: "Not senior", 1: "Senior"})]:
        for level, g in test.assign(p=p, offer=rule).groupby(column):
            group_rows.append({"factor": column, "group": names[level] if names else level, "customers": len(g), "actual_churn": round(float(g["churned"].mean()), 4),
                               "mean_predicted": round(float(g["p"].mean()), 4), "share_offered": round(float(g["offer"].mean()), 4)})
    pd.DataFrame(group_rows).to_csv(config.REPORTS / "group_report.csv", index=False)

    with open(config.REPORTS / "metrics.json", "w") as fh:
        json.dump(results, fh, indent=2)
    print(json.dumps(results, indent=2))
    print(contract.round(3), tenure.round(3), internet.round(3), payment.round(3), odds.round(2).to_string(), deciles.round(3).to_string(), sensitivity.to_string(), pd.DataFrame(group_rows).to_string(), sep="\n")


if __name__ == "__main__":
    main()
