
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from pathlib import Path
from datetime import datetime

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="SolarVision",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 2. PROJECT PATHS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
GRAPH_DIR = BASE_DIR / "graphs"

DATA_PATH = DATA_DIR / "combined_solar_data.csv"

LR_MODEL_PATH = MODEL_DIR / "linear_regression_model.pkl"
RF_MODEL_PATH = MODEL_DIR / "random_forest_model.pkl"

FEATURES = [
    "IRRADIATION",
    "MODULE_TEMPERATURE",
    "AMBIENT_TEMPERATURE",
    "HOUR"
]

TARGET = "AC_POWER"


# =====================================================
# 3. CUSTOM DESIGN
# =====================================================

# =====================================================
# 3. CUSTOM DARK DESIGN
# =====================================================

st.markdown("""
<style>

/* MAIN BACKGROUND */

.stApp {
    background-color: #0B1110;
    color: #F1F5F2;
}

/* MAIN CONTENT */

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background-color: #101C19;
    border-right: 1px solid #263A32;
}

[data-testid="stSidebar"] * {
    color: #F1F5F2;
}

/* SIDEBAR RADIO */

[data-testid="stSidebar"] [role="radiogroup"] {
    gap: 10px;
}

[data-testid="stSidebar"] [role="radio"] {
    background-color: transparent;
    border-radius: 10px;
    padding: 12px;
}

[data-testid="stSidebar"] [role="radio"]:hover {
    background-color: #20382F;
}

/* HEADINGS */

h1, h2, h3 {
    color: #F1F5F2 !important;
    font-weight: 700;
}

/* TEXT */

p, label, .stMarkdown {
    color: #B8C9C0;
}

/* METRIC CARDS */

[data-testid="stMetric"] {
    background-color: #16231F;
    border: 1px solid #294238;
    padding: 20px;
    border-radius: 14px;
    box-shadow: 0 4px 15px rgba(0,0,0,0.15);
}

[data-testid="stMetricLabel"] {
    color: #9BAFA5 !important;
}

[data-testid="stMetricValue"] {
    color: #20C982 !important;
}

/* BUTTONS */

.stButton > button {
    background-color: #20C982;
    color: #07130E;
    border: none;
    border-radius: 9px;
    font-weight: 700;
    padding: 10px 20px;
}

.stButton > button:hover {
    background-color: #16A86B;
    color: #FFFFFF;
}

/* DOWNLOAD BUTTONS */

.stDownloadButton > button {
    background-color: #20382F;
    color: #20C982;
    border: 1px solid #32634C;
    border-radius: 9px;
    font-weight: 600;
}

/* INPUT FIELDS */

.stNumberInput input,
.stTextInput input {
    background-color: #16231F;
    color: #FFFFFF;
    border: 1px solid #365044;
}

/* SELECT BOXES */

.stSelectbox div[data-baseweb="select"] > div {
    background-color: #16231F;
    color: #FFFFFF;
    border-color: #365044;
}

/* SLIDERS */

.stSlider [data-baseweb="slider"] {
    color: #20C982;
}

/* DATAFRAMES */

[data-testid="stDataFrame"] {
    border: 1px solid #294238;
    border-radius: 10px;
}

/* DIVIDERS */

hr {
    border-color: #294238;
}

/* CAPTIONS */

.stCaption {
    color: #8FA69A;
}

/* ALERTS */

[data-testid="stAlert"] {
    border-radius: 10px;
}

/* CHART BACKGROUND */

[data-testid="stPlotlyChart"],
[data-testid="stVegaLiteChart"] {
    background-color: #16231F;
    border-radius: 12px;
}

/* PROGRESS BAR */

.stProgress > div > div > div > div {
    background-color: #20C982;
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# 4. LOAD DATA
# =====================================================

@st.cache_data
def load_data(path):

    data = pd.read_csv(path)

    data["DATE_TIME"] = pd.to_datetime(
        data["DATE_TIME"],
        errors="coerce"
    )

    data = data.dropna(
        subset=["DATE_TIME"]
    )

    data = data.sort_values(
        "DATE_TIME"
    ).reset_index(drop=True)

    return data


if not DATA_PATH.exists():

    st.error(
        f"Dataset not found: {DATA_PATH}"
    )

    st.stop()


try:

    data = load_data(str(DATA_PATH))

except Exception as error:

    st.error(f"Unable to load dataset: {error}")

    st.stop()


required_columns = FEATURES + [TARGET, "DATE_TIME"]

missing_columns = [
    column for column in required_columns
    if column not in data.columns
]

if missing_columns:

    st.error(
        f"Missing required dataset columns: {missing_columns}"
    )

    st.stop()


# =====================================================
# 5. LOAD TRAINED MODELS
# =====================================================

@st.cache_resource
def load_models():

    lr_model = joblib.load(LR_MODEL_PATH)

    rf_model = joblib.load(RF_MODEL_PATH)

    return lr_model, rf_model


models_available = (
    LR_MODEL_PATH.exists()
    and RF_MODEL_PATH.exists()
)

if models_available:

    try:

        linear_model, random_forest_model = load_models()

    except Exception as error:

        linear_model = None
        random_forest_model = None

        st.error(
            f"Unable to load trained models: {error}"
        )

else:

    linear_model = None
    random_forest_model = None

    st.warning(
        "One or both trained model files are missing. "
        "Dashboard and analytics remain available, "
        "but prediction and model evaluation require both models."
    )


# =====================================================
# 6. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.markdown("""
<div style="padding: 15px 5px 20px 5px;">

<h1 style="color:white; font-size:27px; margin-bottom:0;">
☀️ SolarVision
</h1>

<p style="
color:#B8D5C3;
font-size:11px;
letter-spacing:2px;
margin-top:5px;">
SOLAR POWER INTELLIGENCE
</p>

</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("---")

st.sidebar.caption("MAIN MENU")

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Dashboard",
        "⚡ Power Prediction",
        "📊 Solar Analytics",
        "🧠 Model Performance"
    ],
    label_visibility="collapsed"
)

st.sidebar.markdown("---")

st.sidebar.markdown("""
<div style="
background-color:#1D5143;
padding:15px;
border-radius:10px;
">

<p style="color:white;font-weight:600;">
☀️ SolarVision
</p>

<p style="color:#C5D9CE;font-size:12px;">
Machine Learning Based Solar Power Analysis
</p>

</div>
""", unsafe_allow_html=True)

st.sidebar.caption("Version 2.0 | 2026")


# =====================================================
# 7. COMMON DATA PREPARATION
# =====================================================

data["DATE"] = data["DATE_TIME"].dt.date

if "HOUR" not in data.columns:

    data["HOUR"] = data["DATE_TIME"].dt.hour

data["HOUR"] = pd.to_numeric(
    data["HOUR"],
    errors="coerce"
)

data["AC_POWER"] = pd.to_numeric(
    data["AC_POWER"],
    errors="coerce"
)

data["IRRADIATION"] = pd.to_numeric(
    data["IRRADIATION"],
    errors="coerce"
)

average_power = data["AC_POWER"].mean()

peak_power = data["AC_POWER"].max()

average_irradiation = data["IRRADIATION"].mean()

total_readings = len(data)

start_date = data["DATE_TIME"].min().strftime("%d %b %Y")

end_date = data["DATE_TIME"].max().strftime("%d %b %Y")


# =====================================================
# PAGE 1: DASHBOARD
# =====================================================

if page == "🏠 Dashboard":

    st.title("☀️ SolarVision Dashboard")

    st.subheader(
        "Solar Power Intelligence and Monitoring"
    )

    st.write(
        "An overview of solar power generation, "
        "environmental conditions and machine learning insights."
    )

    st.divider()

    # ---------------------------------------------
    # DATASET INFORMATION
    # ---------------------------------------------

    st.subheader("Dataset Overview")

    st.caption(
        f"Historical data period: {start_date} – {end_date}"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Readings",
        f"{total_readings:,}"
    )

    col2.metric(
        "Average AC Power",
        f"{average_power:,.2f} W"
    )

    col3.metric(
        "Peak AC Power",
        f"{peak_power:,.2f} W"
    )

    col4.metric(
        "Average Irradiation",
        f"{average_irradiation:.3f}"
    )

    st.divider()

    # ---------------------------------------------
    # DAILY POWER TREND
    # ---------------------------------------------

    st.subheader("Daily Average Power Generation")

    daily_power = (
        data.groupby("DATE")["AC_POWER"]
        .mean()
        .reset_index()
    )

    st.line_chart(
        daily_power,
        x="DATE",
        y="AC_POWER",
        color="#237A55",
        height=350,
        width="stretch"
    )

    st.caption(
        "This chart shows the average AC power recorded "
        "on each day in the historical dataset."
    )

    st.divider()

    # ---------------------------------------------
    # HOURLY POWER GENERATION
    # ---------------------------------------------

    st.subheader("Average Power Generation by Hour")

    hourly_power = (
        data.groupby("HOUR")["AC_POWER"]
        .mean()
        .reset_index()
        .sort_values("HOUR")
    )

    st.bar_chart(
        hourly_power,
        x="HOUR",
        y="AC_POWER",
        color="#F5B82E",
        height=350,
        width="stretch"
    )

    st.caption(
        "Compare average electricity generation "
        "across different hours of the day."
    )

    st.divider()

    # ---------------------------------------------
    # ENVIRONMENTAL CONDITIONS
    # ---------------------------------------------

    st.subheader("Environmental Conditions")

    env_col1, env_col2 = st.columns(2)

    with env_col1:

        st.write("**Average Module Temperature**")

        st.metric(
            "Module Temperature",
            f"{data['MODULE_TEMPERATURE'].mean():.2f} °C"
        )

    with env_col2:

        st.write("**Average Ambient Temperature**")

        st.metric(
            "Ambient Temperature",
            f"{data['AMBIENT_TEMPERATURE'].mean():.2f} °C"
        )

    st.divider()

    st.subheader("Recent Dataset Records")

    st.dataframe(
        data.tail(10),
        width="stretch",
        hide_index=True
    )

    st.download_button(
        "⬇️ Download Historical Dataset",
        data=data.to_csv(index=False).encode("utf-8"),
        file_name="SolarVision_Historical_Data.csv",
        mime="text/csv"
    )

    st.caption(
        "SolarVision | Historical Solar Power Analysis"
    )


# =====================================================
# PAGE 2: POWER PREDICTION
# =====================================================

elif page == "⚡ Power Prediction":

    st.title("⚡ Solar Power Prediction")

    st.write(
        "Predict solar power generation using "
        "environmental conditions and trained machine learning models."
    )

    st.divider()

    if linear_model is None or random_forest_model is None:

        st.error(
            "Prediction unavailable. Please check your model files."
        )

        st.stop()

    st.subheader("Enter Solar Conditions")

    col1, col2 = st.columns(2)

    with col1:

        irradiation = st.number_input(
            "Irradiation (W/m²)",
            min_value=0.0,
            max_value=2.0,
            value=0.5,
            step=0.01
        )

        module_temp = st.number_input(
            "Module Temperature (°C)",
            min_value=0.0,
            max_value=100.0,
            value=35.0
        )

    with col2:

        ambient_temp = st.number_input(
            "Ambient Temperature (°C)",
            min_value=-10.0,
            max_value=60.0,
            value=25.0
        )

        hour = st.slider(
            "Hour of the Day",
            min_value=0,
            max_value=23,
            value=12
        )

    st.divider()

    selected_model = st.selectbox(
        "Select Prediction Model",
        [
            "Linear Regression",
            "Random Forest"
        ]
    )

    if st.button(
        "Generate Prediction",
        type="primary"
    ):

        input_data = pd.DataFrame({

            "IRRADIATION": [irradiation],

            "MODULE_TEMPERATURE": [module_temp],

            "AMBIENT_TEMPERATURE": [ambient_temp],

            "HOUR": [hour]

        })

        try:

            lr_prediction = float(
                linear_model.predict(input_data)[0]
            )

            rf_prediction = float(
                random_forest_model.predict(input_data)[0]
            )

            lr_prediction = max(0, lr_prediction)

            rf_prediction = max(0, rf_prediction)

            if selected_model == "Linear Regression":

                prediction = lr_prediction

            else:

                prediction = rf_prediction

            if prediction < 5000:

                generation_level = "Low"

            elif prediction < 15000:

                generation_level = "Moderate"

            else:

                generation_level = "High"

            prediction_time = datetime.now()

            st.session_state["prediction_result"] = {
                "prediction": prediction,
                "lr_prediction": lr_prediction,
                "rf_prediction": rf_prediction,
                "selected_model": selected_model,
                "generation_level": generation_level,
                "prediction_time": prediction_time,
                "irradiation": irradiation,
                "module_temp": module_temp,
                "ambient_temp": ambient_temp,
                "hour": hour
            }

        except Exception as error:

            st.error(f"Prediction failed: {error}")

    # ---------------------------------------------
    # DISPLAY PREDICTION
    # ---------------------------------------------

    if "prediction_result" in st.session_state:

        result = st.session_state["prediction_result"]

        prediction = result["prediction"]

        st.divider()

        st.success("Prediction Generated Successfully!")

        st.subheader("Prediction Result")

        st.metric(
            "Predicted AC Power",
            f"{prediction:,.2f} W"
        )

        MAX_POWER = 25000

        gauge_value = max(
            0,
            min(prediction / MAX_POWER, 1)
        )

        st.progress(gauge_value)

        st.caption(
            f"{gauge_value * 100:.1f}% of "
            f"{MAX_POWER:,} W reference scale"
        )

        if result["generation_level"] == "Low":

            st.info("Generation Level: Low")

        elif result["generation_level"] == "Moderate":

            st.warning("Generation Level: Moderate")

        else:

            st.success("Generation Level: High")

        st.caption(
            "Generation categories are illustrative, "
            "and the gauge uses a 25,000 W reference scale."
        )

        st.divider()

        st.subheader("Prediction Comparison")

        prediction_data = pd.DataFrame({

            "Model": [
                "Linear Regression",
                "Random Forest"
            ],

            "Predicted AC Power (W)": [
                result["lr_prediction"],
                result["rf_prediction"]
            ]

        })

        st.bar_chart(
            prediction_data,
            x="Model",
            y="Predicted AC Power (W)",
            color="#F5B82E",
            height=350,
            width="stretch"
        )

        st.dataframe(
            prediction_data,
            width="stretch",
            hide_index=True
        )

        st.divider()

        st.subheader("Input Summary")

        summary_col1, summary_col2 = st.columns(2)

        with summary_col1:

            st.write(
                f"**Irradiation:** {result['irradiation']} W/m²"
            )

            st.write(
                f"**Module Temperature:** {result['module_temp']} °C"
            )

        with summary_col2:

            st.write(
                f"**Ambient Temperature:** {result['ambient_temp']} °C"
            )

            st.write(
                f"**Hour:** {result['hour']}:00"
            )

        # -----------------------------------------
        # DOWNLOAD REPORT
        # -----------------------------------------

        report_data = pd.DataFrame({

            "Prediction Date": [
                result["prediction_time"].strftime("%Y-%m-%d")
            ],

            "Prediction Time": [
                result["prediction_time"].strftime("%H:%M:%S")
            ],

            "Irradiation (W/m²)": [
                result["irradiation"]
            ],

            "Module Temperature (°C)": [
                result["module_temp"]
            ],

            "Ambient Temperature (°C)": [
                result["ambient_temp"]
            ],

            "Hour": [
                result["hour"]
            ],

            "Selected Model": [
                result["selected_model"]
            ],

            "Linear Regression Prediction (W)": [
                result["lr_prediction"]
            ],

            "Random Forest Prediction (W)": [
                result["rf_prediction"]
            ],

            "Final Prediction (W)": [
                result["prediction"]
            ],

            "Generation Level": [
                result["generation_level"]
            ]

        })

        st.divider()

        st.subheader("Download Prediction Report")

        st.download_button(
            "⬇️ Download Prediction Report",
            data=report_data.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="SolarVision_Prediction_Report.csv",
            mime="text/csv"
        )


# =====================================================
# PAGE 3: SOLAR ANALYTICS
# =====================================================

elif page == "📊 Solar Analytics":

    st.title("📊 Solar Data Analytics")

    st.write(
        "Explore historical solar generation, "
        "environmental conditions and saved analysis graphs."
    )

    st.divider()

    # ---------------------------------------------
    # ANALYTICS SUMMARY
    # ---------------------------------------------

    st.subheader("Historical Data Summary")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Observations",
        f"{len(data):,}"
    )

    col2.metric(
        "Average AC Power",
        f"{average_power:,.2f} W"
    )

    col3.metric(
        "Peak AC Power",
        f"{peak_power:,.2f} W"
    )

    st.divider()

    # ---------------------------------------------
    # SAVED EDA GRAPHS
    # ---------------------------------------------

    st.subheader("Exploratory Data Analysis Graphs")

    graph_files = [
    GRAPH_DIR / "1_sunlight_vs_electricity.png",
    GRAPH_DIR / "2_panel_temperature_vs_electricity.png",
    GRAPH_DIR / "3_electricity_by_hour.png",
    GRAPH_DIR / "4_relationship_heatmap.png"
]

    if graph_files:

        for graph_file in graph_files:

            graph_title = (
                graph_file.stem
                .replace("_", " ")
                .title()
            )

            st.markdown(f"**{graph_title}**")

            st.image(
                str(graph_file),
                width="stretch"
            )

            st.divider()

    else:

        st.warning(
            "No saved graphs found in your graphs folder. "
            "Please run your EDA Python script."
        )

    # ---------------------------------------------
    # INTERACTIVE HOURLY ANALYSIS
    # ---------------------------------------------

    st.subheader("Hourly Power Analysis")

    hourly_data = (
        data.groupby("HOUR")["AC_POWER"]
        .mean()
        .reset_index()
        .sort_values("HOUR")
    )

    st.bar_chart(
        hourly_data,
        x="HOUR",
        y="AC_POWER",
        color="#237A55",
        height=350,
        width="stretch"
    )

    st.divider()

    # ---------------------------------------------
    # DATASET PREVIEW
    # ---------------------------------------------

    st.subheader("Dataset Preview")

    st.dataframe(
        data.head(20),
        width="stretch",
        hide_index=True
    )

    st.download_button(
        "⬇️ Download Complete Dataset",
        data=data.to_csv(index=False).encode("utf-8"),
        file_name="SolarVision_Complete_Dataset.csv",
        mime="text/csv"
    )


# =====================================================
# PAGE 4: MODEL PERFORMANCE
# =====================================================

elif page == "🧠 Model Performance":

    st.title("🧠 Model Performance")

    st.write(
        "Evaluate and compare the performance "
        "of your Linear Regression and Random Forest models."
    )

    st.divider()

    if linear_model is None or random_forest_model is None:

        st.error(
            "Model evaluation unavailable. "
            "Please check both trained model files."
        )

        st.stop()

    try:

        # -----------------------------------------
        # PREPARE CHRONOLOGICAL DATA
        # -----------------------------------------

        evaluation_data = data.copy()

        evaluation_data = evaluation_data.dropna(
            subset=FEATURES + [TARGET]
        )

        evaluation_data = evaluation_data.sort_values(
            "DATE_TIME"
        ).reset_index(drop=True)

        X = evaluation_data[FEATURES]

        y = evaluation_data[TARGET]

        split_index = int(
            len(evaluation_data) * 0.8
        )

        X_test = X.iloc[split_index:]

        y_test = y.iloc[split_index:]

        if len(X_test) == 0:

            st.error("Not enough data for model evaluation.")

            st.stop()

        # -----------------------------------------
        # MODEL PREDICTIONS
        # -----------------------------------------

        lr_predictions = linear_model.predict(X_test)

        rf_predictions = random_forest_model.predict(X_test)

        # -----------------------------------------
        # CALCULATE METRICS
        # -----------------------------------------

        def calculate_metrics(actual, predicted):

            mae = mean_absolute_error(
                actual,
                predicted
            )

            mse = mean_squared_error(
                actual,
                predicted
            )

            rmse = np.sqrt(mse)

            r2 = r2_score(
                actual,
                predicted
            )

            return {
                "MAE (W)": mae,
                "MSE (W²)": mse,
                "RMSE (W)": rmse,
                "R² Score": r2
            }

        lr_metrics = calculate_metrics(
            y_test,
            lr_predictions
        )

        rf_metrics = calculate_metrics(
            y_test,
            rf_predictions
        )

        # -----------------------------------------
        # MODEL COMPARISON
        # -----------------------------------------

        st.subheader("Comparison of Both Models")

        performance_data = pd.DataFrame({

            "Metric": [
                "MAE (W)",
                "MSE (W²)",
                "RMSE (W)",
                "R² Score"
            ],

            "Linear Regression": [
                lr_metrics["MAE (W)"],
                lr_metrics["MSE (W²)"],
                lr_metrics["RMSE (W)"],
                lr_metrics["R² Score"]
            ],

            "Random Forest": [
                rf_metrics["MAE (W)"],
                rf_metrics["MSE (W²)"],
                rf_metrics["RMSE (W)"],
                rf_metrics["R² Score"]
            ]

        })

        st.dataframe(
            performance_data,
            width="stretch",
            hide_index=True
        )

        st.caption(
            "Lower MAE, MSE and RMSE are better. "
            "An R² score closer to 1 indicates a better fit."
        )

        st.divider()

        # -----------------------------------------
        # RANDOM FOREST METRICS
        # -----------------------------------------

        st.subheader("Random Forest Performance")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Mean Absolute Error",
            f"{rf_metrics['MAE (W)']:,.2f} W"
        )

        col2.metric(
            "Root Mean Squared Error",
            f"{rf_metrics['RMSE (W)']:,.2f} W"
        )

        col3.metric(
            "R² Score",
            f"{rf_metrics['R² Score']:.4f}"
        )

        st.caption(
            "R² is a measure of model fit, "
            "not percentage prediction accuracy."
        )

        st.divider()

        # -----------------------------------------
        # ACTUAL VS PREDICTED
        # -----------------------------------------

        st.subheader("Actual vs Predicted Power")

        display_count = min(
            100,
            len(y_test)
        )

        fig1, ax1 = plt.subplots(figsize=(11, 5))

        ax1.plot(
            np.arange(display_count),
            y_test.iloc[:display_count].values,
            label="Actual Power",
            linewidth=2
        )

        ax1.plot(
            np.arange(display_count),
            rf_predictions[:display_count],
            label="Random Forest Prediction",
            linewidth=2
        )

        ax1.set_title(
            "Actual vs Predicted Electricity Generation"
        )

        ax1.set_xlabel("Test Data Readings")

        ax1.set_ylabel("AC Power (W)")

        ax1.legend()

        ax1.grid(alpha=0.3)

        fig1.tight_layout()

        st.pyplot(fig1)

        plt.close(fig1)

        st.caption(
            "The closer the two lines are, "
            "the closer the predictions are to actual readings."
        )

        st.divider()

        # -----------------------------------------
        # ERROR DISTRIBUTION
        # -----------------------------------------

        st.subheader("Prediction Error Distribution")

        errors = y_test.values - rf_predictions

        fig2, ax2 = plt.subplots(figsize=(10, 5))

        ax2.hist(
            errors,
            bins=30,
            edgecolor="black",
            alpha=0.7
        )

        ax2.axvline(
            0,
            linestyle="--",
            linewidth=2,
            label="Zero Error"
        )

        ax2.set_title(
            "Random Forest Prediction Errors"
        )

        ax2.set_xlabel(
            "Error (Actual - Predicted) in Watts"
        )

        ax2.set_ylabel("Number of Readings")

        ax2.legend()

        ax2.grid(axis="y", alpha=0.3)

        fig2.tight_layout()

        st.pyplot(fig2)

        plt.close(fig2)

        st.caption(
            "Positive errors mean the model underpredicted. "
            "Negative errors mean it overpredicted."
        )

        st.divider()

        # -----------------------------------------
        # FEATURE IMPORTANCE
        # -----------------------------------------

        st.subheader("Random Forest Feature Importance")

        importance_data = pd.DataFrame({

            "Feature": FEATURES,

            "Importance": random_forest_model.feature_importances_

        })

        importance_data = importance_data.sort_values(
            "Importance",
            ascending=True
        )

        st.bar_chart(
            importance_data,
            x="Importance",
            y="Feature",
            horizontal=True,
            color="#237A55",
            height=350,
            width="stretch"
        )

        st.dataframe(
            importance_data.sort_values(
                "Importance",
                ascending=False
            ),
            width="stretch",
            hide_index=True
        )

        st.caption(
            "Feature importance shows how much the Random Forest "
            "model relied on each feature. It does not establish causation."
        )

        st.divider()

        # -----------------------------------------
        # DOWNLOAD EVALUATION REPORT
        # -----------------------------------------

        st.subheader("Download Model Evaluation Report")

        evaluation_report = performance_data.copy()

        st.dataframe(
            evaluation_report,
            width="stretch",
            hide_index=True
        )

        st.download_button(
            "⬇️ Download Model Evaluation Report",
            data=evaluation_report.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="SolarVision_Model_Evaluation.csv",
            mime="text/csv"
        )

        st.info(
            "Both models are evaluated on the same chronological "
            "80/20 test split. The dataset covers May–June 2020."
        )

    except Exception as error:

        st.error(
            f"Unable to calculate model performance: {error}"
        )

        st.write(
            "Check your dataset columns and trained model files."
        )


# =====================================================
# 8. FOOTER
# =====================================================

st.divider()

st.caption(
    "SolarVision | Solar Power Prediction and Analysis System | 2026"
)
