# Customer Churn Prediction System

Customer churn prediction notebook (`churn_prediction_system.ipynb`) and interactive Streamlit prediction app (`app.py`) built with Python, pandas, matplotlib, scikit-learn, and Streamlit on the IBM Telco Customer Churn dataset.

## Folder Structure

```text
.
├── churn_prediction_system.ipynb   # Main notebook (cleaning, EDA plots, modeling, evaluation, sample prediction)
├── app.py                          # Streamlit web interface matching the notebook's preprocessing & models
├── data/
│   └── Telco-Customer-Churn.csv    # Raw IBM Telco Customer Churn dataset (7,043 rows, 21 columns)
├── requirements.txt                # Required Python packages
└── README.md
```

## Dataset Source & License

- **Dataset:** IBM Telco Customer Churn sample data (`data/Telco-Customer-Churn.csv`)
- **Source URL:** `https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv`
- **License / Usage Note:** Public synthetic sample telecom dataset published by IBM for educational and demonstration purposes (repository distributed under Apache License 2.0). Contains no real customer PII.

## Setup & Run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the notebook:
   ```bash
   jupyter notebook churn_prediction_system.ipynb
   ```
   *(Note: Cell 1 currently reads `"Telco-Customer-Churn.csv"`; ensure the path points to `"data/Telco-Customer-Churn.csv"` when running from the repository root.)*
3. Launch the prediction app:
   ```bash
   python -m streamlit run app.py
   ```

## Model Results (Test Set, 80/20 Stratified Split, Scaled Inputs)

Training rows: **5,634** | Testing rows: **1,409** (`1,035` No Churn / `374` Churn)

| Model | Parameters | Accuracy | Churn Precision | Churn Recall | Churn F1 | Confusion Matrix (`TN, FP / FN, TP`) |
|---|---|---:|---:|---:|---:|---|
| **Logistic Regression** | `max_iter=1000` | **80.70%** | 0.66 | 0.57 | 0.61 | `[[925, 110], [162, 212]]` |
| **Decision Tree** | `max_depth=5, random_state=42` | 79.42% | 0.63 | 0.54 | 0.58 | `[[917, 118], [172, 202]]` |

## Links

- **Explanation Video (5–10 min, Google Drive / YouTube Unlisted):** `<Add shareable link before submission>`
- **GitHub Repository:** `<Add GitHub URL if applicable>`

## AI Usage Disclosure

- AI assistance was used to build the Streamlit interface (`app.py`) matching the notebook's models and to update `README.md` and `requirements.txt`.
- All code and modeling work inside `churn_prediction_system.ipynb`, review, verification, and the explanation video are the author's own work.
