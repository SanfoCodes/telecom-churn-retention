"""How well the model ranks, whether its probabilities are right, and what a campaign would earn."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from . import config


def scores(y, p) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    return {
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
        "mean_predicted": round(float(p.mean()), 4),
        "actual_rate": round(float(y.mean()), 4),
    }


def decile_table(y, p) -> pd.DataFrame:
    """Ten equal groups from highest to lowest predicted risk."""
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    df["decile"] = 10 - pd.qcut(df["p"].rank(method="first"), 10, labels=False)
    table = df.groupby("decile").agg(customers=("y", "size"), predicted=("p", "mean"), actual=("y", "mean"), churners=("y", "sum")).reset_index()
    table["cumulative_share_of_churners"] = table["churners"].cumsum() / table["churners"].sum()
    return table


def worth_an_offer(p, monthly_charge, save_rate=config.SAVE_RATE, offer_cost=config.OFFER_COST) -> np.ndarray:
    """The decision rule: make the offer when the expected gain is larger than its cost.

    expected gain = chance of leaving x chance the offer saves them x value of the customer
    """
    value = config.VALUE_MONTHS * np.asarray(monthly_charge)
    return np.asarray(p) * save_rate * value > offer_cost


def campaign_profit(y, monthly_charge, targeted, save_rate=config.SAVE_RATE, offer_cost=config.OFFER_COST) -> dict:
    """Expected profit of a campaign, given who really left.

    Every targeted customer costs one offer. Of the targeted customers who were going to leave,
    a share (the save rate) stays, and each of those is worth twelve months of their charge.
    """
    y, charge, targeted = np.asarray(y), np.asarray(monthly_charge), np.asarray(targeted).astype(bool)
    value_saved = save_rate * (config.VALUE_MONTHS * charge[targeted & (y == 1)]).sum()
    cost = offer_cost * targeted.sum()
    return {
        "customers_targeted": int(targeted.sum()),
        "share_targeted": round(float(targeted.mean()), 4),
        "churners_targeted": int((targeted & (y == 1)).sum()),
        "share_of_churners_reached": round(float((targeted & (y == 1)).sum() / (y == 1).sum()), 4),
        "expected_customers_saved": round(float(save_rate * (targeted & (y == 1)).sum()), 1),
        "revenue_saved": round(float(value_saved), 0),
        "offer_cost": round(float(cost), 0),
        "profit": round(float(value_saved - cost), 0),
    }


def top_share(score, share) -> np.ndarray:
    """Flag the highest-scoring share of customers."""
    score = np.asarray(score)
    flagged = np.zeros(len(score), dtype=bool)
    flagged[np.argsort(-score, kind="stable")[: int(round(len(score) * share))]] = True
    return flagged


def profit_curve(y, monthly_charge, score, shares) -> pd.DataFrame:
    """Profit from targeting the top x% by a score, for each x."""
    return pd.DataFrame([{"share_targeted": s, "profit": campaign_profit(y, monthly_charge, top_share(score, s))["profit"]} for s in shares])
