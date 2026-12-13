"""Charts for the report."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import config

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9a9a9a"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update(
    {
        "figure.dpi": 150, "savefig.bbox": "tight", "font.size": 10,
        "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.titlecolor": INK,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False,
    }
)


def _save(fig, name):
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES / name)
    plt.close(fig)


def rate_bars(labels, rates, title, xlabel, name, figsize=(7.0, 3.5)):
    fig, ax = plt.subplots(figsize=figsize)
    values = np.asarray(rates) * 100
    bars = ax.bar(labels, values, color=BLUE, width=0.66)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + values.max() * 0.02, f"{value:.0f}%", ha="center", fontsize=9, color=INK)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Churn rate (%)")
    ax.set_ylim(0, values.max() * 1.15)
    ax.grid(axis="x", visible=False)
    _save(fig, name)


def odds(table, name):
    table = table.sort_values("odds_ratio")
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    colours = [ORANGE if v > 1 else BLUE for v in table["odds_ratio"]]
    ax.barh(table["feature"], table["odds_ratio"] - 1, left=1, color=colours, height=0.68)
    for y_pos, value in enumerate(table["odds_ratio"]):
        ax.text(value + (0.04 if value > 1 else -0.04), y_pos, f"{value:.2f}", va="center", ha="left" if value > 1 else "right", fontsize=8.5, color=INK)
    ax.axvline(1, color=MUTED, linewidth=1)
    ax.set_xscale("log")
    ax.set_xticks([0.1, 0.25, 0.5, 1, 2, 4], ["0.1", "0.25", "0.5", "1", "2", "4"])
    ax.minorticks_off()
    ax.set_xlim(0.07, 4.5)
    ax.set_title("What raises and lowers the odds of leaving")
    ax.set_xlabel("Odds ratio against the base customer (log scale). Right of 1 = more likely to leave")
    ax.grid(axis="y", visible=False)
    _save(fig, name)


def deciles(table, name):
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    x = np.arange(len(table))
    ax.bar(x - 0.2, table["actual"] * 100, width=0.38, color=BLUE, label="Actual")
    ax.bar(x + 0.2, table["predicted"] * 100, width=0.38, color=ORANGE, label="Predicted")
    ax.set_xticks(x, table["decile"].astype(str))
    ax.set_title("Predicted and actual churn by risk group (test set)")
    ax.set_xlabel("Risk group (1 = the tenth of customers the model is most worried about)")
    ax.set_ylabel("Churn rate (%)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    _save(fig, name)


def gains(table, name):
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    x = np.arange(0, 110, 10)
    y = np.concatenate([[0], table["cumulative_share_of_churners"].to_numpy() * 100])
    ax.plot(x, y, color=BLUE, linewidth=2, marker="o", markersize=5, label="Model")
    ax.plot([0, 100], [0, 100], color=MUTED, linewidth=1, linestyle="--", label="Random")
    ax.set_title("Share of churners reached (test set)")
    ax.set_xlabel("Share of customers contacted, riskiest first (%)")
    ax.set_ylabel("Share of all churners reached (%)")
    ax.legend(loc="lower right")
    _save(fig, name)


def profit_curves(curves, markers, name):
    """curves: list of (label, table, colour). markers: list of (label, share, profit)."""
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for label, table, colour in curves:
        ax.plot(table["share_targeted"] * 100, table["profit"] / 1000, color=colour, linewidth=2, label=label)
    for label, share, profit in markers:
        ax.scatter([share * 100], [profit / 1000], color=INK, s=45, zorder=3)
        ax.annotate(label, (share * 100, profit / 1000), textcoords="offset points", xytext=(-30, 10), color=INK, fontsize=9)
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.set_title("Campaign profit by how many customers get the offer (test set)")
    ax.set_xlabel("Share of customers targeted (%)")
    ax.set_ylabel("Expected profit (thousands of dollars)")
    ax.legend(loc="center", bbox_to_anchor=(0.64, 0.50))
    _save(fig, name)


def campaign_bars(labels, profits, name):
    fig, ax = plt.subplots(figsize=(7.2, 3.5))
    values = np.asarray(profits) / 1000
    bars = ax.bar(labels, values, color=[GREY] * (len(labels) - 1) + [BLUE], width=0.62)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + values.max() * 0.02, f"{value:,.1f}k", ha="center", fontsize=9, color=INK)
    ax.set_title("Expected campaign profit on the test set (thousands of dollars)")
    ax.set_ylabel("Profit")
    ax.set_ylim(min(0, values.min() * 1.15), values.max() * 1.15)
    ax.grid(axis="x", visible=False)
    _save(fig, name)
