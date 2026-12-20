# Customer Churn Prediction System

End-to-end customer churn prediction notebook (`churn_prediction_system.ipynb`) built with Python, pandas, matplotlib, and scikit-learn on the IBM Telco Customer Churn dataset.

## Folder Structure

```text
.
├── churn_prediction_system.ipynb   # Main notebook (cleaning, modeling, evaluation, sample prediction)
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
3. Run all cells top to bottom. The notebook loads `data/Telco-Customer-Churn.csv` and uses the scaled training/test arrays (`X_train_scaled`, `X_test_scaled`).

## Current Model Results (Test Set, 80/20 Stratified Split, Scaled Inputs)

| Model | Accuracy | Churn Precision | Churn Recall | Churn F1 |
|---|---:|---:|---:|---:|
| **Logistic Regression** | **80.70%** | 0.66 | 0.57 | 0.61 |
| **Decision Tree (`max_depth=5`)** | 79.42% | 0.63 | 0.54 | 0.58 |

## AI Usage Disclosure

- AI assistance was used for generating this `README.md` (and helping fix the CSV path, scaled-array usage, and trailing empty cell in the notebook).
- All modeling decisions, code review, EDA additions, and explanation video are completed and verified by the author.
