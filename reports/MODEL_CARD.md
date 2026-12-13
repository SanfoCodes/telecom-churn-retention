# Model card: telecom customer churn

| | |
|---|---|
| **Purpose** | Estimate each customer's chance of leaving, and decide who should receive a retention offer |
| **Model** | Logistic regression on yes/no features (almost unpenalised, so coefficients read as odds ratios) |
| **Challenger** | Gradient boosted trees |
| **Data** | IBM Telco Customer Churn sample dataset (a fictional company): 7,043 customers, 26.5% churned |
| **Split** | Random 80/20, stratified by churn. Model comparison by 5-fold cross-validation on the training customers |
| **Inputs** | Tenure band, contract, internet type, payment method, billing, phone products, six add-ons, senior citizen, partner, dependents |
| **Not used** | Gender; monthly charge (99.9% determined by the services, which are inputs) |
| **Decision rule** | Offer when: chance of leaving x save rate x 12 months of charge > offer cost |

## Performance on the test set (1,409 customers, 374 churned)

| Measure | Logistic regression | Gradient boosting |
|---|---|---|
| ROC-AUC (5-fold cross-validation, training customers) | 0.847 | 0.844 |
| ROC-AUC (test) | 0.844 | 0.843 |
| Brier score (test) | 0.137 | 0.138 |

- Riskiest tenth of customers: 74% churn. Riskiest two tenths contain 50% of all churners.
- Mean predicted churn 26.8%, actual 26.5%.

## Campaign result on the test set

Assumptions: offer costs $50, saves 30% of customers who would have left, a saved customer is worth 12 months of their charge.

| Who gets the offer | Customers | Expected profit |
|---|---|---|
| Everyone | 1,409 | $27,524 |
| Riskiest 20% | 282 | $38,217 |
| All month-to-month customers | 773 | $45,296 |
| Model's expected-value rule | 627 | $53,336 |

## Known weaknesses

- Sample data for a fictional company. The method is the point, not the numbers.
- A snapshot: no test on a later period.
- The campaign profit rests on three assumptions that the data cannot check. The save rate matters most.
- Predicts who will leave, not who can be persuaded to stay. Those are different groups.
- Seniors receive offers at about twice the rate of other customers (76% against 39%), because senior citizen is an input and seniors churn more.

## Not for

Pricing, credit or service decisions. The model is designed to choose who receives a beneficial offer.
