# Data

## Source

**Telco Customer Churn**, a sample dataset published by IBM.

- Downloaded from IBM's GitHub repository: https://github.com/IBM/telco-customer-churn-on-icp4d
- Also widely available on Kaggle: https://www.kaggle.com/datasets/blastchar/telco-customer-churn

**This is sample data created by IBM to demonstrate its analytics products. It describes a fictional telecom company, not a real carrier's customers.** It is realistic in structure and is the standard public dataset for churn work, but no conclusion from it should be read as a fact about any real company.

The file is not stored in this repository. `python run_pipeline.py` downloads it into `data/raw/` on first run (about 1 MB).

It has 7,043 customers, one row each, and 21 columns. "Churn" means the customer left within the last month.

## Columns

| Column in the file | Name in this project | Meaning |
|---|---|---|
| `customerID` | `customer_id` | Identifier |
| `Churn` | `churned` | Left within the last month. **The target.** |
| `tenure` | `tenure_months` | Months with the company |
| `MonthlyCharges` | `monthly_charge` | Current monthly bill in dollars. Used to value a customer, not as a model input. |
| `TotalCharges` | not used | Everything billed so far. Roughly tenure x monthly charge, so it adds nothing. Blank for 11 new customers. |
| `Contract` | `contract` | Month-to-month, One year, Two year |
| `InternetService` | `internet` | DSL, Fiber optic, or none |
| `PaymentMethod` | `payment_method` | Electronic check, Mailed check, Bank transfer, Credit card |
| `PaperlessBilling` | `paperless_billing` | Yes / No |
| `PhoneService`, `MultipleLines` | `phone_service`, `multiple_lines` | Phone products |
| `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` | same, in lower case | Internet add-ons. "No internet service" is treated as not having the add-on. |
| `SeniorCitizen` | `senior` | 1 if the customer is a senior citizen |
| `Partner`, `Dependents` | `partner`, `dependents` | Household |
| `gender` | `gender` | Not used by the model |

## What the data cannot tell you

- **It is a snapshot.** There are no dates, so there is no way to test the model on a later period, and no way to see what a customer did in the weeks before leaving.
- **No usage or service data**: no call volumes, data use, outages, complaints or support contacts. In real churn models these are usually the strongest signals.
- **No reason for leaving**, and no record of earlier retention offers.
- **No cost or margin data.** Customer value is approximated from the monthly charge.
