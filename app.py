import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="Customer Churn Prediction", layout="centered")

DATA_PATH = "data/Telco-Customer-Churn.csv"


@st.cache_resource
def load_and_train():
    """Replicate the exact preprocessing and models from churn_prediction_system.ipynb."""
    df = pd.read_csv(DATA_PATH)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df = df.drop("customerID", axis=1)
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    X = df.drop("Churn", axis=1)
    y = df["Churn"]

    # Match the notebook's encoding, split, and scaling
    X_encoded = pd.get_dummies(X, drop_first=True)
    feature_columns = X_encoded.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree (max_depth=5)": DecisionTreeClassifier(max_depth=5, random_state=42),
    }

    metrics = {}
    for name, clf in models.items():
        clf.fit(X_train_scaled, y_train)
        y_pred = clf.predict(X_test_scaled)
        y_prob = clf.predict_proba(X_test_scaled)[:, 1]
        report = classification_report(y_test, y_pred, output_dict=True)
        metrics[name] = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": report["1"]["precision"],
            "recall": report["1"]["recall"],
            "f1": report["1"]["f1-score"],
            "roc_auc": roc_auc_score(y_test, y_prob),
            "cm": confusion_matrix(y_test, y_pred),
        }

    return models, scaler, feature_columns, metrics


def validate_inputs(tenure, monthly_charges, total_charges, phone, multiple_lines, internet, addons):
    errors = []
    warnings = []

    if tenure < 0 or tenure > 120:
        errors.append("Tenure must be between 0 and 120 months.")
    if monthly_charges <= 0 or monthly_charges > 500:
        errors.append("Monthly Charges must be greater than 0 and at most 500.")
    if total_charges < 0 or total_charges > 50000:
        errors.append("Total Charges must be between 0 and 50,000.")

    if tenure == 0 and total_charges > 0:
        warnings.append("Tenure is 0 months, but Total Charges is greater than 0.")
    elif tenure > 0 and total_charges == 0:
        warnings.append("Tenure is greater than 0, but Total Charges is 0.")

    if phone == "No" and multiple_lines != "No phone service":
        warnings.append("Phone Service is 'No', so Multiple Lines was set to 'No phone service'.")
        multiple_lines = "No phone service"
    elif phone == "Yes" and multiple_lines == "No phone service":
        errors.append("Multiple Lines cannot be 'No phone service' when Phone Service is 'Yes'.")

    if internet == "No":
        changed = [k for k, v in addons.items() if v != "No internet service"]
        if changed:
            warnings.append(
                f"Internet Service is 'No', so {', '.join(changed)} set to 'No internet service'."
            )
            addons = {k: "No internet service" for k in addons}
    else:
        invalid = [k for k, v in addons.items() if v == "No internet service"]
        if invalid:
            errors.append(
                f"{', '.join(invalid)} cannot be 'No internet service' when Internet Service is '{internet}'."
            )

    return errors, warnings, multiple_lines, addons


def main():
    st.title("Customer Churn Prediction")
    st.write(
        "Enter customer details below to estimate whether the customer is likely to stay or churn. "
        "This app uses the same preprocessing and models as `churn_prediction_system.ipynb`."
    )

    try:
        models, scaler, feature_columns, metrics = load_and_train()
    except FileNotFoundError:
        st.error(f"Dataset not found at `{DATA_PATH}`. Run the app from the project root folder.")
        st.stop()
    except Exception as exc:
        st.error(f"Failed to load dataset or train models: {exc}")
        st.stop()

    with st.sidebar:
        st.header("Model Settings")
        model_choice = st.selectbox("Select Model", list(models.keys()), index=0)
        m = metrics[model_choice]
        st.write(f"**Accuracy:** {m['accuracy'] * 100:.2f}%")
        st.write(f"**Churn Precision:** {m['precision']:.2f}")
        st.write(f"**Churn Recall:** {m['recall']:.2f}")
        st.write(f"**Churn F1-Score:** {m['f1']:.2f}")
        st.write(f"**ROC-AUC:** {m['roc_auc']:.3f}")

        st.divider()
        st.caption(
            "Note: Predictions are statistical estimates based on historical data, not guarantees."
        )

    with st.form("churn_form"):
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Customer & Account")
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
            partner = st.selectbox("Partner", ["No", "Yes"])
            dependents = st.selectbox("Dependents", ["No", "Yes"])
            tenure = st.number_input("Tenure (months)", min_value=0, max_value=120, value=6, step=1)
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )
            monthly_charges = st.number_input(
                "Monthly Charges ($)", min_value=0.0, max_value=500.0, value=75.0, step=1.0
            )
            total_charges = st.number_input(
                "Total Charges ($)", min_value=0.0, max_value=50000.0, value=450.0, step=10.0
            )

        with col2:
            st.subheader("Services")
            phone = st.selectbox("Phone Service", ["Yes", "No"])
            multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
            internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
            online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
            online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
            device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
            tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
            streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
            streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

        submitted = st.form_submit_button("Predict Churn", type="primary")

    if submitted:
        addons = {
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
        }

        errors, warnings, multiple_lines, addons = validate_inputs(
            tenure, monthly_charges, total_charges, phone, multiple_lines, internet, addons
        )

        if errors:
            for err in errors:
                st.error(err)
        else:
            for warn in warnings:
                st.warning(warn)

            customer = {
                "gender": gender,
                "SeniorCitizen": senior,
                "Partner": partner,
                "Dependents": dependents,
                "tenure": tenure,
                "PhoneService": phone,
                "MultipleLines": multiple_lines,
                "InternetService": internet,
                **addons,
                "Contract": contract,
                "PaperlessBilling": paperless,
                "PaymentMethod": payment_method,
                "MonthlyCharges": monthly_charges,
                "TotalCharges": total_charges,
            }

            try:
                input_df = pd.DataFrame([customer])
                input_encoded = pd.get_dummies(input_df, drop_first=False).reindex(
                    columns=feature_columns, fill_value=0
                )
                input_scaled = scaler.transform(input_encoded)

                clf = models[model_choice]
                prediction = int(clf.predict(input_scaled)[0])
                probability = float(clf.predict_proba(input_scaled)[0][1])

                st.divider()
                c1, c2 = st.columns(2)
                if prediction == 1:
                    c1.metric("Prediction", "Likely to Churn (Yes)")
                else:
                    c1.metric("Prediction", "Likely to Stay (No)")
                c2.metric("Estimated Churn Probability", f"{probability * 100:.1f}%")

                st.progress(min(max(probability, 0.0), 1.0))
                st.info(
                    "This probability is a statistical estimate based on historical customer patterns, "
                    "**not a guarantee** that a specific customer will stay or cancel. "
                    "Use human judgment before taking retention actions."
                )
            except Exception as exc:
                st.error(f"Could not generate prediction: {exc}")

    with st.expander("View Model Comparison (Test Set — 1,409 Customers)"):
        rows = []
        for name, m in metrics.items():
            rows.append({
                "Model": name,
                "Accuracy": f"{m['accuracy'] * 100:.2f}%",
                "Churn Precision": round(m["precision"], 2),
                "Churn Recall": round(m["recall"], 2),
                "Churn F1": round(m["f1"], 2),
                "ROC-AUC": round(m["roc_auc"], 3),
            })
        st.table(pd.DataFrame(rows))


if __name__ == "__main__":
    main()
