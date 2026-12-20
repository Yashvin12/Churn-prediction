# Customer Churn Prediction System

Simple, reproducible customer churn prediction workflow built inside a single Jupyter notebook (`churn_prediction_system.ipynb`) using Python, pandas, matplotlib, and scikit-learn on the IBM Telco Customer Churn dataset.

## Folder Structure

```text
.
├── churn_prediction_system.ipynb   # Complete executed notebook (cleaning, EDA, modeling, eval, demo, insights)
├── data/
│   └── Telco-Customer-Churn.csv    # Raw IBM Telco Customer Churn dataset (7,043 rows, 21 columns)
├── requirements.txt                # Required Python packages
└── README.md
```

## Dataset Source & License

- **Dataset:** IBM Telco Customer Churn sample data (`Telco-Customer-Churn.csv`)
- **Source URL:** `https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv`
- **License / Usage Note:** Public synthetic sample telecom dataset published by IBM for educational and demonstration purposes (repository distributed under Apache License 2.0). Contains no real customer PII.

## Setup & Run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Open the notebook:
   ```bash
   jupyter notebook churn_prediction_system.ipynb
   ```
3. Run all cells top to bottom. The notebook loads `data/Telco-Customer-Churn.csv` directly and includes an interactive `predict_churn(customer)` demo in Section 5 (no Streamlit required).

## Model Comparison (80/20 Stratified Split, Scaled Inputs)

| Model | Train Acc (%) | Test Acc (%) | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 80.65 | 80.70 | 0.658 | 0.567 | 0.609 | 0.842 |
| **LogReg (balanced) — selected** | **75.13** | **74.02** | **0.507** | **0.786** | **0.616** | **0.841** |
| Decision Tree (`max_depth=5`) | 80.23 | 79.42 | 0.631 | 0.540 | 0.582 | 0.827 |
| Random Forest (`n=200, depth=10`) | 86.60 | 80.55 | 0.668 | 0.532 | 0.592 | 0.844 |

**Why `LogReg (balanced)` was selected:**
- Standard models miss over 40% of churners (`Recall = 0.53–0.57`).
- Balancing class weights cuts missed churners (`FN`) from **162** down to **80** (`Recall = 0.786`, highest `F1 = 0.616`) with almost no overfitting, while increasing false positives (`FP`) from **110** to **286** (a clear business trade-off documented in Section 4).

## Top Insights

1. Month-to-month contracts churn at **42.71%** vs **11.27%** (1-year) and **2.83%** (2-year).
2. First-year customers (`0–12 mo`) churn at **47.44%** (median tenure: `10` mo churners vs `38` mo retained).
3. Fiber optic churns at **41.89%** overall (vs **18.96%** DSL), rising to **54.61%** on month-to-month + Fiber optic.
4. Electronic check payers churn at **45.29%** vs **15.24%–16.71%** for automatic payments.
5. Churners pay higher median monthly charges (**$79.65** vs **$64.43**) and accounts without `OnlineSecurity` or `TechSupport` churn ~2x more (~31% vs ~15%).

*(These reflect correlations in historical data, not causal proof.)*

## AI Assistance & Review Disclosure

Per DevTech IT Solution's submission guidelines, disclose any assistance used during development honestly:
- This notebook was cleaned up, expanded, and executed with AI coding assistance based on your initial draft notebook.
- Before submitting, review every cell and edit comments/notes into your own words so you can clearly explain each decision in the 5–10 minute walkthrough video and any follow-up evaluation.
