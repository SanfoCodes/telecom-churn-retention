# Telecom Churn and Retention Targeting

A model of which telecom customers are likely to leave, and a rule for which of them should get a retention offer once the cost of the offer is counted.

Churn is the standard problem for a data scientist at a phone or internet provider. Winning a new customer costs far more than keeping one, so carriers run retention campaigns: a discount or an upgrade for customers who look likely to leave. The hard question is not "who will leave?" but **"who is worth an offer?"** This project answers both, and keeps the model simple enough to explain to a marketing team.

> **About the data:** this project uses IBM's Telco Customer Churn sample dataset, which describes a fictional company. It is the standard public dataset for this problem. The method is real; the numbers are not facts about any real carrier.

## Contents

1. [The business problem](#the-business-problem)
2. [Results at a glance](#results-at-a-glance)
3. [Data](#data)
4. [Approach](#approach)
5. [Results in detail](#results-in-detail)
6. [Limitations](#limitations)
7. [How to run it](#how-to-run-it)
8. [Repository layout](#repository-layout)
9. [What I would do next](#what-i-would-do-next)

## The business problem

In this dataset 26.5% of customers left in the last month, and they were paying more than average: $74 a month against $61 for those who stayed. Churners account for 30% of monthly revenue.

A retention offer costs money, and it costs the same whether or not the customer was going to leave. That creates three ways to waste it:

- Offer to a customer who was never going to leave: the discount is given away for nothing.
- Offer to a customer on a cheap plan: even if it works, the customer was worth less than the offer.
- Skip a valuable customer who then leaves.

So the campaign needs two things from a model:

| Need | Why | Where it is handled here |
|---|---|---|
| A good ranking | To find the customers at risk | ROC-AUC, risk groups, share of churners reached |
| Accurate probabilities | The offer decision multiplies the probability by money, so a probability that is too high or too low gives the wrong decision | Calibration check |
| Reasons | Marketing needs to know what drives churn, to design the offer | Odds ratios from a logistic regression |

**The question for this project:** estimate each customer's chance of leaving, explain what drives it, and decide who should get a retention offer so that the campaign makes the most money.

## Results at a glance

Test set: 1,409 customers the model never saw, 374 of whom left.

- **The model ranks well.** ROC-AUC is 0.84. Of the tenth of customers it is most worried about, 74% left. The riskiest fifth contains half of all churners.
- **Its probabilities are accurate**: 26.8% predicted against 26.5% actual overall, and close in every risk group.
- **A simple model matched a complex one.** Logistic regression scored 0.847 in cross-validation, gradient boosting 0.844. The simple one is used, because every coefficient can be read.
- **Three things drive churn most:** a month-to-month contract, being a new customer, and fiber optic internet. A two-year contract cuts the odds of leaving by 82% compared with month-to-month, all else equal. Fiber optic multiplies them by 2.5.
- **Targeting by expected value earns the most.** Under the stated assumptions, the campaign's expected profit on the test set is:

| Who gets the offer | Customers | Expected profit |
|---|---|---|
| Everyone | 1,409 | $27,524 |
| The riskiest 20% | 282 | $38,217 |
| Every month-to-month customer (a rule of thumb) | 773 | $45,296 |
| **Customers where expected gain exceeds the cost (the model's rule)** | **627** | **$53,336** |

- **The rule is close to the best possible cut.** It chose 44.5% of customers without any tuning. Looking back, the most profitable share to target was 46%, worth $53,906.
- **The answer depends heavily on one assumption**: how often an offer actually keeps a customer. At a 10% save rate and a $100 offer, almost nobody is worth targeting. The data cannot tell us the save rate. Only a trial can.

## Data

IBM's Telco Customer Churn sample dataset: **7,043 customers, one row each**, with their contract, services, billing, tenure and whether they left in the last month. The pipeline downloads it on first run. The column guide is in [`data/README.md`](data/README.md).

![Churn by contract](reports/figures/01_churn_by_contract.png)

![Churn by tenure](reports/figures/02_churn_by_tenure.png)

![Churn by internet service](reports/figures/03_churn_by_internet.png)

Month-to-month customers leave 15 times as often as two-year customers. More than half of customers in their first six months leave. Fiber optic customers leave more than twice as often as DSL customers, which is a finding for the business as much as for the model: the premium product has a retention problem.

These charts each look at one thing at a time, and the factors overlap (new customers are mostly month-to-month). The model separates them.

## Approach

### 1. Split

A random 80/20 split, keeping the churn rate equal on both sides: 5,634 customers to train on and 1,409 to test. The data is a single snapshot with no dates, so a split by time is not possible (see Limitations).

### 2. Features

Every input is a yes/no column, so each coefficient reads as "compared with the base customer". The base customer is in their first six months, on a month-to-month contract, with DSL, paying by bank transfer, with no add-ons. Tenure is cut into five bands, because its effect is not a straight line: the first months matter far more than the later years.

Two columns are deliberately left out:

- **Gender.** Churn is the same for men and women (26.6% and 26.4%), and it should not decide who gets an offer.
- **Monthly charge.** The price is 99.9% determined by which services the customer has (R² = 0.999), and the services are already inputs. Including both would split one effect across many columns, and the coefficients would stop making sense. The monthly charge is used later, to value the customer.

### 3. Two models, compared by cross-validation

- **Logistic regression**, with almost no penalty, so the coefficients are plain odds ratios.
- **Gradient boosted trees**, as a challenger that can find combinations of features.

With only 5,634 training customers, a single validation set would be small and noisy. So the models are compared with **5-fold cross-validation**: the training customers are split into five parts, and each part is predicted by a model trained on the other four. The test set is kept aside until the end.

### 4. The offer decision

For each customer:

```
expected gain  =  chance of leaving  x  chance the offer keeps them  x  value of the customer
make the offer if  expected gain  >  cost of the offer
```

With the assumptions used here:

| Assumption | Value | Set in |
|---|---|---|
| Cost of one offer | $50 | `src/config.py` |
| Share of would-be leavers the offer keeps (save rate) | 30% | `src/config.py` |
| Value of a kept customer | 12 months of their monthly charge | `src/config.py` |

**These are assumptions, not findings.** A real team would use its own figures, and section 6 shows how the answer changes with them.

The rule sets a different bar for each customer. Someone paying $100 a month is worth an offer at a 14% chance of leaving. Someone paying $25 a month needs a 56% chance. That is why accurate probabilities matter here and a ranking alone is not enough.

### 5. Measuring the campaign

On the test set, where we know who left, a campaign's expected profit is: for every targeted customer who did leave, 30% of twelve months of their charge; minus $50 for every targeted customer.

## Results in detail

### Model comparison

| | Logistic regression | Gradient boosting |
|---|---|---|
| ROC-AUC, 5-fold cross-validation | **0.847** | 0.844 |
| ROC-AUC, test | **0.844** | 0.843 |
| Brier score, test (lower is better) | **0.137** | 0.138 |

The two are effectively tied. On a small table of yes/no facts, there is little for a complex model to find that a simple one misses. Logistic regression is the final model.

### What drives churn

![Odds ratios](reports/figures/04_odds_ratios.png)

Each bar is the effect of one characteristic with everything else held equal. The full table is in [`reports/odds_ratios.csv`](reports/odds_ratios.csv).

| Characteristic | Odds of leaving, against the base customer |
|---|---|
| Fiber optic internet (against DSL) | 2.53 times |
| Paperless billing | 1.46 times |
| Pays by electronic check (against bank transfer) | 1.44 times |
| Tech support add-on | 0.73 times |
| Online security add-on | 0.68 times |
| One-year contract (against month-to-month) | 0.46 times |
| Two-year contract | 0.18 times |
| Tenure over 48 months (against 0-6 months) | 0.15 times |

What a marketing team could take from this:

- **Contract length is the strongest lever the company controls.** Moving a customer from month-to-month to a one-year contract is associated with halving the odds of leaving.
- **Fiber optic customers leave more even after accounting for everything else.** That points to price or service quality on that product.
- **Security and support add-ons go with staying.** Customers who use more of the service are more tied in.

A caution: these are associations. Customers who choose a two-year contract may be people who were never going to leave. The model cannot say that putting a customer on a long contract would make them stay.

### Ranking and calibration

![Predicted and actual by risk group](reports/figures/05_predicted_vs_actual.png)

| Risk group | Predicted churn | Actual churn |
|---|---|---|
| 1 (riskiest tenth) | 76% | 74% |
| 2 | 59% | 58% |
| 3 | 45% | 40% |
| 4 | 33% | 34% |
| 5 | 23% | 29% |
| 6 | 15% | 14% |
| 7 | 8% | 11% |
| 8 | 4% | 4% |
| 9 | 2% | 1% |
| 10 (safest tenth) | 1% | 1% |

Predicted and actual are within six percentage points in every group. The probabilities can be trusted in the offer calculation.

![Gains](reports/figures/06_gains.png)

Contacting the riskiest 20% reaches 50% of churners. The riskiest 30% reaches 65%.

### The campaign

![Profit curve](reports/figures/07_profit_curve.png)

The curve shows expected profit as more customers are targeted, riskiest first. It rises while the customers being added are likely enough to leave, peaks, then falls as offers go to customers who were staying anyway. Offering to everyone ends at $27,524, because most of the $70,450 spent on offers goes to customers who were never leaving.

Weighting risk by the monthly charge (blue) is a little better than risk alone (orange) nearly everywhere, because it puts high-paying customers first.

![Campaign comparison](reports/figures/08_campaign_comparison.png)

| Who gets the offer | Customers targeted | Churners reached | Offer cost | Revenue saved | Profit |
|---|---|---|---|---|---|
| Everyone | 1,409 | 100% | $70,450 | $97,974 | $27,524 |
| Riskiest 20% | 282 | 50% | $14,100 | $52,317 | $38,217 |
| All month-to-month customers | 773 | 88% | $38,650 | $83,946 | $45,296 |
| **Model's rule** | **627** | **80%** | **$31,350** | **$84,686** | **$53,336** |

Three things to read from this:

- **The obvious rule of thumb is good.** "Offer to every month-to-month customer" needs no model and earns $45,296. The model has to beat that, not just beat doing nothing.
- **The model's rule earns 18% more than the rule of thumb**, by making 146 fewer offers and saving slightly more revenue.
- **Targeting too few is a real mistake.** The riskiest 20% is the most efficient list per offer, but it leaves money behind: many customers at moderate risk are still worth $50.

With perfect knowledge of who would leave, the campaign would earn $79,274. The model's rule gets two thirds of that.

### How much the answer depends on the assumptions

Share of customers the rule targets, and its profit, under different assumptions (full table in [`reports/sensitivity.csv`](reports/sensitivity.csv)):

| Save rate | Offer costs $25 | Offer costs $50 | Offer costs $100 |
|---|---|---|---|
| 10% | 36% targeted, $12,866 | 20% targeted, $3,804 | 1% targeted, $169 |
| 20% | 50% targeted, $41,364 | 36% targeted, $25,732 | 20% targeted, $7,608 |
| 30% | 56% targeted, $72,837 | **45% targeted, $53,336** | 30% targeted, $27,005 |
| 50% | 65% targeted, $136,577 | 54% targeted, $113,838 | 40% targeted, $79,050 |

The profit swings from almost nothing to over $100,000 depending on the save rate. Two conclusions hold across the table:

- **The rule adapts.** When offers are expensive or weak, it targets fewer people, and it never loses money. Offering to everyone loses money in six of the twelve cases.
- **The save rate is the number the business most needs to measure**, and it cannot come from this data.

### A check by group

| Group | Actual churn | Share offered |
|---|---|---|
| Women | 28.1% | 44.8% |
| Men | 25.1% | 44.2% |
| Not senior | 23.3% | 38.6% |
| Senior | 44.1% | 76.1% |

Men and women are treated alike. Seniors get offers twice as often, because senior citizen is a model input and seniors leave more. Since the offer is a benefit, this favours seniors. A company should still decide deliberately whether age should drive offers, and it would not be acceptable for a decision that penalises customers.

## Limitations

- **Sample data for a fictional company.** Nothing here is a fact about a real carrier.
- **Risk is not the same as persuadability.** The model finds customers likely to leave. Some of them cannot be kept by any offer, and some customers who look safe would respond well. The right target is the customer whose behaviour the offer *changes*. Measuring that needs a trial with a control group, and a different kind of model (uplift modelling).
- **The save rate is assumed to be the same for everyone.** In reality it varies by customer and by offer.
- **Customers who would have stayed are assumed to cost only the offer.** If the offer is a monthly discount, giving it to a loyal customer also lowers their future revenue, which would make broad targeting look worse.
- **A snapshot with a random split.** A real churn model is trained on one period and tested on a later one.
- **No usage, service quality or complaint data**, which usually predict churn best.
- **Customer value is revenue, not profit**, and is capped at twelve months.
- **Odds ratios are associations**, not effects of changing a customer's contract or services.
- **A small test set.** 1,409 customers and 374 churners, so the profit figures have a real margin of error.

## How to run it

Requires Python 3.10 or later.

```bash
git clone https://github.com/SanfoCodes/telecom-churn-retention.git
cd telecom-churn-retention
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run_pipeline.py           # downloads about 1 MB on first run, then takes a few seconds
python -m pytest -q              # 8 tests
```

The pipeline rewrites everything under `reports/`. To try other campaign assumptions, change `OFFER_COST`, `SAVE_RATE` or `VALUE_MONTHS` in `src/config.py` and run it again.

## Repository layout

```
telecom-churn-retention/
├── run_pipeline.py            Runs everything, start to finish
├── src/
│   ├── config.py              Paths, split, campaign assumptions
│   ├── data.py                Download, tidy, split
│   ├── features.py            Yes/no features with a stated base customer
│   ├── models.py              Logistic regression, gradient boosting, cross-validation, odds ratios
│   ├── metrics.py             Scores, risk groups, the offer rule, campaign profit
│   └── plots.py               All figures
├── tests/test_project.py      Checks on cleaning, features, the offer rule and profit
├── data/README.md             Source, column guide, what the data cannot tell you
└── reports/
    ├── metrics.json           Every number quoted in this README
    ├── odds_ratios.csv
    ├── deciles.csv
    ├── campaigns.csv
    ├── profit_curve.csv
    ├── sensitivity.csv
    ├── churn_by_segment.csv
    ├── group_report.csv
    ├── MODEL_CARD.md
    └── figures/
```

## What I would do next

1. **Run the campaign as a trial**: hold back a random control group that gets no offer, and measure the real save rate.
2. **Build an uplift model** from that trial, to target customers the offer actually changes.
3. **Use customer lifetime value** in place of twelve months of revenue, with margin.
4. **Add usage and service data**: support calls, outages, data use, bill changes.
5. **Model time to churn** (survival analysis), to see not only who is at risk but when.

## Tech stack

Python, pandas, NumPy, scikit-learn, Matplotlib, pytest.
