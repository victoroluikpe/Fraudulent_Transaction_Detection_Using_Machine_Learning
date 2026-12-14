
import streamlit as st
import requests
import pandas as pd
from datetime import datetime

from config.constant import csv_path
from src.pipeline.inference_pipeline import load_historical_data


# --------------------------------------------------
# LOAD HISTORICAL DATA
# --------------------------------------------------

historical_data = load_historical_data(csv_path)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Fraud Detection Analytics",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}
[data-testid="stMetric"] {
    background-color: rgba(128,128,128,0.08);
    padding: 18px;
    border-radius: 10px;
    border: 1px solid rgba(128,128,128,0.15);
}
div.stButton > button {
    width: 100%;
    border-radius: 8px;
    height: 42px;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# API CONFIGURATION
# --------------------------------------------------

st.sidebar.title("Fraud Detection")
st.sidebar.caption("Machine Learning Analytics Platform")

API_URL = st.sidebar.text_input(
    "FastAPI Base URL",
    value="http://127.0.0.1:8000"
).strip().rstrip("/")

PREDICT_URL = f"{API_URL}/predict"
TRAINING_URL = f"{API_URL}/training"
HEALTH_URL = f"{API_URL}/health"


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "batch_results" not in st.session_state:
    st.session_state.batch_results = pd.DataFrame()

if "single_result" not in st.session_state:
    st.session_state.single_result = None

if "training_result" not in st.session_state:
    st.session_state.training_result = None


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def get_historical_options(column):

    if column not in historical_data.columns:
        return []

    values = (
        historical_data[column]
        .dropna()
        .astype(str)
        .str.strip()
    )

    return sorted(values[values != ""].unique().tolist())


def check_api_health():

    try:
        response = requests.get(
            HEALTH_URL,
            timeout=10
        )

        response.raise_for_status()

        return response.json()

    except requests.exceptions.RequestException:
        return None


def make_prediction(transaction):

    try:
        response = requests.post(
            PREDICT_URL,
            json=transaction,
            timeout=60
        )

        if response.status_code == 200:
            return response.json()

        try:
            error = response.json().get(
                "detail",
                response.text
            )
        except ValueError:
            error = response.text

        return {"error": str(error)}

    except requests.exceptions.RequestException as e:

        return {"error": str(e)}


def calculate_fraud_statistics(data):

    if data.empty or "is_fraud" not in data.columns:
        return 0, 0, 0, 0

    valid = data["is_fraud"].dropna().astype(int)

    total = len(valid)
    fraud = int(valid.sum())
    legitimate = total - fraud

    fraud_rate = (
        (fraud / total) * 100
        if total > 0 else 0
    )

    return total, fraud, legitimate, fraud_rate


def display_metrics(data):

    total, fraud, legitimate, fraud_rate = (
        calculate_fraud_statistics(data)
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Transactions", f"{total:,}")
    col2.metric("Fraud Detected", f"{fraud:,}")
    col3.metric("Legitimate Transactions", f"{legitimate:,}")
    col4.metric("Fraud Rate", f"{fraud_rate:.2f}%")


def create_transaction(row):

    return {
        "timestamp": str(row["timestamp"]),
        "customer_id": str(row["customer_id"]),
        "home_country": str(row["home_country"]),
        "source_currency": str(row["source_currency"]),
        "dest_currency": str(row["dest_currency"]),
        "channel": str(row["channel"]),
        "amount_src": float(row["amount_src"]),
        "fee": float(row["fee"]),
        "new_device": str(row.get("new_device", "No")),
        "ip_country": str(row["ip_country"]),
        "location_mismatch": str(
            row.get("location_mismatch", "No")
        ),
        "ip_risk_score": float(row["ip_risk_score"]),
        "kyc_tier": str(row["kyc_tier"]),
        "account_age_days": int(row["account_age_days"]),
        "device_trust_score": float(row["device_trust_score"]),
        "risk_score_internal": float(row["risk_score_internal"]),
        "corridor_risk": float(row["corridor_risk"])
    }


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Single Prediction",
        "Batch Prediction",
        "Model Management"
    ]
)

st.sidebar.divider()

if st.sidebar.button("Check API Connection"):

    health = check_api_health()

    if health:
        st.sidebar.success("API is connected")
    else:
        st.sidebar.error("API connection failed")


# --------------------------------------------------
# OVERVIEW
# --------------------------------------------------

if page == "Overview":

    st.title("Fraud Detection Dashboard")

    st.caption(
        "Real-time transaction monitoring and machine learning analytics"
    )

    health = check_api_health()

    if health:

        st.success("FastAPI connection established")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "API Status",
            health.get("status", "Unknown").upper()
        )

        col2.metric(
            "Model Status",
            "Loaded" if health.get("model_loaded") else "Not Loaded"
        )

        col3.metric(
            "Historical Data",
            "Loaded" if health.get("historical_data_loaded") else "Not Loaded"
        )

        if health.get("training_in_progress"):
            st.warning("Model training is in progress")
        else:
            st.info("Model training is inactive")

    else:

        st.error(
            "Cannot connect to FastAPI. "
            "Check your backend URL and make sure the API is running."
        )

    st.divider()

    st.subheader("Historical Dataset")

    col1, col2 = st.columns(2)

    col1.metric(
        "Historical Transactions",
        f"{len(historical_data):,}"
    )

    col2.metric(
        "Historical Customers",
        (
            f"{historical_data['customer_id'].nunique():,}"
            if "customer_id" in historical_data.columns
            else "N/A"
        )
    )

    st.divider()

    st.subheader("Transaction Analytics")

    if not st.session_state.batch_results.empty:

        data = st.session_state.batch_results

        successful = data[
            data["is_fraud"].notna()
        ].copy()

        display_metrics(successful)

        if not successful.empty:

            col1, col2 = st.columns(2)

            with col1:

                st.subheader("Fraud Distribution")

                distribution = (
                    successful["is_fraud"]
                    .astype(int)
                    .map({
                        0: "Legitimate",
                        1: "Fraud"
                    })
                    .value_counts()
                )

                st.bar_chart(distribution)

            with col2:

                st.subheader("Fraud Probability")

                st.bar_chart(
                    successful["fraud_probability"].dropna()
                )

            if "channel" in successful.columns:

                st.subheader("Fraud by Transaction Channel")

                channel_data = (
                    successful.groupby("channel")["is_fraud"]
                    .sum()
                )

                st.bar_chart(channel_data)

            if "home_country" in successful.columns:

                st.subheader("Fraud by Home Country")

                country_data = (
                    successful.groupby("home_country")["is_fraud"]
                    .sum()
                    .sort_values(ascending=False)
                )

                st.bar_chart(country_data)

    else:

        st.info(
            "Run a prediction or upload a batch CSV "
            "to view transaction analytics."
        )


# --------------------------------------------------
# SINGLE TRANSACTION PREDICTION
# --------------------------------------------------

elif page == "Single Prediction":

    st.title("Real-Time Fraud Detection")

    st.caption(
        "Analyse individual transactions using your registered ML model."
    )

    # Dynamic categorical options from historical data

    customer_ids = get_historical_options("customer_id")
    home_countries = get_historical_options("home_country")
    source_currencies = get_historical_options("source_currency")
    dest_currencies = get_historical_options("dest_currency")
    channels = get_historical_options("channel")
    new_devices = get_historical_options("new_device")
    ip_countries = get_historical_options("ip_country")
    location_mismatches = get_historical_options("location_mismatch")
    kyc_tiers = get_historical_options("kyc_tier")

    required_options = {
        "Customer ID": customer_ids,
        "Home Country": home_countries,
        "Source Currency": source_currencies,
        "Destination Currency": dest_currencies,
        "Channel": channels,
        "New Device": new_devices,
        "IP Country": ip_countries,
        "Location Mismatch": location_mismatches,
        "KYC Tier": kyc_tiers
    }

    missing_options = [
        name for name, values in required_options.items()
        if not values
    ]

    if missing_options:

        st.error(
            "Missing historical dataset values for: "
            + ", ".join(missing_options)
        )

        st.stop()

    with st.form("transaction_form"):

        st.subheader("Customer and Transaction Information")

        col1, col2, col3 = st.columns(3)

        with col1:

            transaction_date = st.date_input(
                "Transaction Date",
                value=datetime.now().date()
            )

            transaction_time = st.time_input(
                "Transaction Time",
                value=datetime.now().time().replace(microsecond=0)
            )

            customer_id = st.selectbox(
                "Customer ID",
                customer_ids
            )

            home_country = st.selectbox(
                "Home Country",
                home_countries
            )

        with col2:

            source_currency = st.selectbox(
                "Source Currency",
                source_currencies
            )

            dest_currency = st.selectbox(
                "Destination Currency",
                dest_currencies
            )

            channel = st.selectbox(
                "Transaction Channel",
                channels
            )

            new_device = st.selectbox(
                "New Device",
                new_devices
            )

        with col3:

            ip_country = st.selectbox(
                "IP Country",
                ip_countries
            )

            location_mismatch = st.selectbox(
                "Location Mismatch",
                location_mismatches
            )

            kyc_tier = st.selectbox(
                "KYC Tier",
                kyc_tiers
            )

        st.divider()

        st.subheader("Financial Information")

        col1, col2 = st.columns(2)

        with col1:

            amount_src = st.number_input(
                "Transaction Amount",
                min_value=0.01,
                value=100.0,
                step=10.0
            )

        with col2:

            fee = st.number_input(
                "Transaction Fee",
                min_value=0.0,
                value=2.0,
                step=0.5
            )

        st.divider()

        st.subheader("Risk Assessment Information")

        col1, col2, col3 = st.columns(3)

        with col1:

            ip_risk_score = st.number_input(
                "IP Risk Score",
                min_value=0.0,
                max_value=100.0,
                value=10.0
            )

            account_age_days = st.number_input(
                "Account Age (Days)",
                min_value=0,
                value=365
            )

        with col2:

            device_trust_score = st.number_input(
                "Device Trust Score",
                min_value=0.0,
                max_value=100.0,
                value=80.0
            )

            risk_score_internal = st.number_input(
                "Internal Risk Score",
                min_value=0.0,
                max_value=100.0,
                value=15.0
            )

        with col3:

            corridor_risk = st.number_input(
                "Corridor Risk",
                min_value=0.0,
                max_value=100.0,
                value=10.0
            )

        st.divider()

        submitted = st.form_submit_button(
            "Analyse Transaction",
            type="primary"
        )

    if submitted:

        transaction = {
            "timestamp": datetime.combine(
                transaction_date,
                transaction_time
            ).isoformat(),
            "customer_id": customer_id,
            "home_country": home_country,
            "source_currency": source_currency,
            "dest_currency": dest_currency,
            "channel": channel,
            "amount_src": amount_src,
            "fee": fee,
            "new_device": new_device,
            "ip_country": ip_country,
            "location_mismatch": location_mismatch,
            "ip_risk_score": ip_risk_score,
            "kyc_tier": kyc_tier,
            "account_age_days": int(account_age_days),
            "device_trust_score": device_trust_score,
            "risk_score_internal": risk_score_internal,
            "corridor_risk": corridor_risk
        }

        with st.spinner("Analysing transaction..."):

            result = make_prediction(transaction)

        if "error" in result:

            st.error(
                f"Prediction failed: {result['error']}"
            )

        else:

            st.session_state.single_result = {
                **transaction,
                **result
            }

            st.success("Transaction analysis completed.")

    if st.session_state.single_result:

        result = st.session_state.single_result

        st.divider()

        st.subheader("Prediction Results")

        if result["is_fraud"] == 1:

            st.error("FRAUDULENT TRANSACTION DETECTED")

        else:

            st.success("LEGITIMATE TRANSACTION")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Fraud Probability",
            f"{result['fraud_probability'] * 100:.2f}%"
        )

        col2.metric(
            "Transaction Velocity (1 Hour)",
            result.get("txn_velocity_1h", "N/A")
        )

        col3.metric(
            "Amount in USD",
            (
                f"${result['amount_usd']:,.2f}"
                if result.get("amount_usd") is not None
                else "N/A"
            )
        )

        if result.get("velocity_spike") is not None:

            st.metric(
                "Velocity Spike",
                result["velocity_spike"]
            )

        st.subheader("Complete Prediction Response")

        st.json(result)


# --------------------------------------------------
# BATCH TRANSACTION PREDICTION
# --------------------------------------------------

elif page == "Batch Prediction":

    st.title("Batch Fraud Detection")

    st.caption(
        "Upload a CSV dataset and analyse multiple transactions."
    )

    uploaded_file = st.file_uploader(
        "Upload Transaction CSV",
        type=["csv"]
    )

    required_columns = [
        "timestamp",
        "customer_id",
        "home_country",
        "source_currency",
        "dest_currency",
        "channel",
        "amount_src",
        "fee",
        "ip_country",
        "ip_risk_score",
        "kyc_tier",
        "account_age_days",
        "device_trust_score",
        "risk_score_internal",
        "corridor_risk"
    ]

    if uploaded_file is not None:

        try:

            batch_data = pd.read_csv(uploaded_file)

            st.subheader("Uploaded Dataset")

            st.write(
                f"Total Transactions: **{len(batch_data):,}**"
            )

            missing_columns = [
                col for col in required_columns
                if col not in batch_data.columns
            ]

            if missing_columns:

                st.error(
                    "Missing required columns: "
                    + ", ".join(missing_columns)
                )

            elif batch_data.empty:

                st.warning("The uploaded CSV contains no transactions.")

            else:

                st.dataframe(
                    batch_data.head(10),
                    use_container_width=True
                )

                st.divider()

                if st.button(
                    "Run Batch Fraud Detection",
                    type="primary"
                ):

                    results = []

                    progress_bar = st.progress(0)
                    status_text = st.empty()

                    for index, row in batch_data.iterrows():

                        try:

                            transaction = create_transaction(row)

                            prediction = make_prediction(transaction)

                            if "error" in prediction:

                                results.append({
                                    **transaction,
                                    "is_fraud": None,
                                    "fraud_probability": None,
                                    "error": prediction["error"]
                                })

                            else:

                                results.append({
                                    **transaction,
                                    **prediction,
                                    "error": None
                                })

                        except Exception as e:

                            results.append({
                                "customer_id": str(
                                    row.get("customer_id", "Unknown")
                                ),
                                "is_fraud": None,
                                "fraud_probability": None,
                                "error": str(e)
                            })

                        progress_bar.progress(
                            (index + 1) / len(batch_data)
                        )

                        status_text.text(
                            f"Processing transaction {index + 1} "
                            f"of {len(batch_data)}"
                        )

                    st.session_state.batch_results = pd.DataFrame(
                        results
                    )

                    status_text.success(
                        "Batch prediction completed."
                    )

                if not st.session_state.batch_results.empty:

                    results_df = st.session_state.batch_results

                    successful = results_df[
                        results_df["is_fraud"].notna()
                    ].copy()

                    failed = len(results_df) - len(successful)

                    st.divider()

                    st.subheader("Batch Prediction Results")

                    display_metrics(successful)

                    if failed > 0:

                        st.warning(
                            f"{failed} transactions failed to process."
                        )

                    if not successful.empty:

                        col1, col2 = st.columns(2)

                        with col1:

                            st.subheader("Fraud Distribution")

                            distribution = (
                                successful["is_fraud"]
                                .astype(int)
                                .map({
                                    0: "Legitimate",
                                    1: "Fraud"
                                })
                                .value_counts()
                            )

                            st.bar_chart(distribution)

                        with col2:

                            st.subheader("Fraud Probability")

                            st.bar_chart(
                                successful["fraud_probability"].dropna()
                            )

                        if "channel" in successful.columns:

                            st.subheader("Channel Performance")

                            channel_stats = (
                                successful.groupby("channel")
                                .agg(
                                    Total_Transactions=("is_fraud", "count"),
                                    Fraud_Detected=("is_fraud", "sum")
                                )
                            )

                            channel_stats["Fraud_Rate_Percent"] = (
                                channel_stats["Fraud_Detected"]
                                / channel_stats["Total_Transactions"]
                                * 100
                            )

                            st.dataframe(
                                channel_stats,
                                use_container_width=True
                            )

                            st.bar_chart(
                                channel_stats["Fraud_Detected"]
                            )

                        if "home_country" in successful.columns:

                            st.subheader("Country Risk Analysis")

                            country_stats = (
                                successful.groupby("home_country")
                                .agg(
                                    Total_Transactions=("is_fraud", "count"),
                                    Fraud_Detected=("is_fraud", "sum")
                                )
                            )

                            country_stats["Fraud_Rate_Percent"] = (
                                country_stats["Fraud_Detected"]
                                / country_stats["Total_Transactions"]
                                * 100
                            )

                            st.dataframe(
                                country_stats,
                                use_container_width=True
                            )

                    st.subheader("Detailed Prediction Results")

                    st.dataframe(
                        results_df,
                        use_container_width=True
                    )

                    csv_data = results_df.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        "Download Prediction Results",
                        data=csv_data,
                        file_name="fraud_detection_results.csv",
                        mime="text/csv"
                    )

        except Exception as e:

            st.error(f"Error reading CSV: {e}")

    else:

        st.info(
            "Upload a CSV containing the required transaction columns."
        )

    if not st.session_state.batch_results.empty:

        if st.button("Clear Batch Results"):

            st.session_state.batch_results = pd.DataFrame()

            st.rerun()


# --------------------------------------------------
# MODEL MANAGEMENT
# --------------------------------------------------

elif page == "Model Management":

    st.title("Model Management")

    st.caption(
        "Monitor your registered ML model and trigger retraining."
    )

    health = check_api_health()

    if health:

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "API Status",
            health.get("status", "Unknown")
        )

        col2.metric(
            "Model Loaded",
            "Yes" if health.get("model_loaded") else "No"
        )

        col3.metric(
            "Historical Data",
            "Yes" if health.get("historical_data_loaded") else "No"
        )

        if health.get("training_in_progress"):

            st.warning("Model training is currently in progress.")

    else:

        st.error("Cannot connect to FastAPI.")

    st.divider()

    st.subheader("Model Retraining")

    st.warning(
        "This will execute your TrainingPipeline "
        "and reload the newly registered MLflow model."
    )

    confirm_training = st.checkbox(
        "I understand that this will start model retraining."
    )

    if st.button(
        "Start Model Retraining",
        type="primary",
        disabled=not confirm_training
    ):

        try:

            with st.spinner(
                "Training model and reloading registered model..."
            ):

                response = requests.post(
                    TRAINING_URL,
                    timeout=(10, 1800)
                )

            if response.status_code == 200:

                result = response.json()

                st.session_state.training_result = result

                st.success(
                    "Model retrained and reloaded successfully."
                )

            else:

                try:
                    error = response.json().get(
                        "detail",
                        response.text
                    )
                except ValueError:
                    error = response.text

                st.error(f"Training failed: {error}")

        except requests.exceptions.Timeout:

            st.error(
                "Training request timed out. "
                "Check the backend training status before retrying."
            )

        except requests.exceptions.RequestException as e:

            st.error(f"Connection error: {e}")

    if st.session_state.training_result:

        result = st.session_state.training_result

        st.divider()

        st.subheader("Latest Training Results")

        st.success(
            result.get("message", "Training completed")
        )

        metrics = result.get("metrics", {})

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Accuracy",
            f"{metrics.get('accuracy', 0) * 100:.2f}%"
        )

        col2.metric(
            "F1 Score",
            f"{metrics.get('f1_score', 0) * 100:.2f}%"
        )

        col3.metric(
            "Recall",
            f"{metrics.get('recall', 0) * 100:.2f}%"
        )

        col4.metric(
            "Precision",
            f"{metrics.get('precision', 0) * 100:.2f}%"
        )

        st.json(result)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.sidebar.divider()

st.sidebar.caption(
    "Fraud Detection Analytics Platform"
)

st.sidebar.caption(
    "Powered by FastAPI, Streamlit and MLflow"
)
