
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


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "models"
GRAPH_DIR = BASE_DIR / "graphs"
DATA_DIR = BASE_DIR / "data"

DATA_PATH = DATA_DIR / "combined_solar_data.csv"


# ==========================================
# 2. LOAD TRAINED MODELS
# ==========================================

linear_model = joblib.load(
    MODEL_DIR / "linear_regression_model.pkl"
)

random_forest_model = joblib.load(
    MODEL_DIR / "random_forest_model.pkl"
)


# ==========================================
# 3. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="SolarVision",
    page_icon="☀️",
    layout="wide"
)


# ==========================================
# 4. SIDEBAR
# ==========================================

st.sidebar.title("☀️ SolarVision")

st.sidebar.caption(
    "Solar Power Prediction and Analysis System"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Home & Prediction",
        "Solar Data Analysis",
        "Model Performance"
    ]
)


# ==========================================
# PAGE 1: HOME & PREDICTION
# ==========================================

if page == "Home & Prediction":

    st.title("☀️ SolarVision")

    st.subheader(
        "Solar Power Prediction and Analysis System"
    )

    st.write(
        "Predict solar power generation using "
        "environmental conditions and machine learning."
    )

    st.divider()

    # ------------------------------------------
    # INPUT SECTION
    # ------------------------------------------

    st.header("Enter Solar Conditions")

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

    # ------------------------------------------
    # MODEL SELECTION
    # ------------------------------------------

    st.header("Select Prediction Model")

    selected_model = st.selectbox(
        "Choose a model",
        [
            "Linear Regression",
            "Random Forest"
        ]
    )

    # ------------------------------------------
    # PREDICTION BUTTON
    # ------------------------------------------

    if st.button(
        "Predict Solar Power",
        type="primary"
    ):

        input_data = pd.DataFrame({

            "IRRADIATION": [irradiation],

            "MODULE_TEMPERATURE": [module_temp],

            "AMBIENT_TEMPERATURE": [ambient_temp],

            "HOUR": [hour]

        })

        # Predictions from both models

        lr_prediction = float(
            linear_model.predict(input_data)[0]
        )

        rf_prediction = float(
            random_forest_model.predict(input_data)[0]
        )

        # Select prediction

        if selected_model == "Linear Regression":

            prediction = lr_prediction

        else:

            prediction = rf_prediction

        # Generation category

        if prediction < 5000:

            generation_level = "Low"

        elif prediction < 15000:

            generation_level = "Moderate"

        else:

            generation_level = "High"

        prediction_time = datetime.now()

        st.divider()

        st.success(
            "Prediction Generated Successfully!"
        )

        # ======================================
        # PREDICTED POWER
        # ======================================

        st.header("Prediction Result")

        st.metric(
            "Predicted AC Power",
            f"{prediction:,.2f} W"
        )

        # ======================================
        # PREDICTION GAUGE
        # ======================================

        st.subheader(
            "Solar Power Generation Gauge"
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

        if generation_level == "Low":

            st.info("Generation Level: Low")

        elif generation_level == "Moderate":

            st.warning("Generation Level: Moderate")

        else:

            st.success("Generation Level: High")

        st.caption(
            "The gauge uses a 25,000 W reference scale. "
            "Generation categories are illustrative."
        )

        st.divider()

        # ======================================
        # PREDICTION COMPARISON
        # ======================================

        st.subheader("Prediction Comparison")

        prediction_data = pd.DataFrame({

            "Model": [
                "Linear Regression",
                "Random Forest"
            ],

            "Predicted AC Power (W)": [
                lr_prediction,
                rf_prediction
            ]

        })

        st.bar_chart(
            prediction_data,
            x="Model",
            y="Predicted AC Power (W)",
            color="#F5B82E",
            height=450,
            use_container_width=False
        )

        st.subheader("Model Predictions")

        st.dataframe(
            prediction_data,
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        # ======================================
        # INPUT SUMMARY
        # ======================================

        st.subheader("Your Input Summary")

        summary_col1, summary_col2 = st.columns(2)

        with summary_col1:

            st.write(
                f"**Irradiation:** {irradiation} W/m²"
            )

            st.write(
                f"**Module Temperature:** {module_temp} °C"
            )

        with summary_col2:

            st.write(
                f"**Ambient Temperature:** {ambient_temp} °C"
            )

            st.write(
                f"**Hour:** {hour}:00"
            )

        st.divider()

        # ======================================
        # DOWNLOADABLE PREDICTION REPORT
        # ======================================

        st.header("📥 Download Prediction Report")

        st.write(
            "Download a CSV report containing your "
            "input conditions and prediction results."
        )

        report_data = pd.DataFrame({

            "Prediction Date": [
                prediction_time.strftime("%Y-%m-%d")
            ],

            "Prediction Time": [
                prediction_time.strftime("%H:%M:%S")
            ],

            "Irradiation (W/m²)": [
                irradiation
            ],

            "Module Temperature (°C)": [
                module_temp
            ],

            "Ambient Temperature (°C)": [
                ambient_temp
            ],

            "Hour": [
                hour
            ],

            "Selected Model": [
                selected_model
            ],

            "Linear Regression Prediction (W)": [
                lr_prediction
            ],

            "Random Forest Prediction (W)": [
                rf_prediction
            ],

            "Final Predicted AC Power (W)": [
                prediction
            ],

            "Generation Level": [
                generation_level
            ]

        })

        csv_report = report_data.to_csv(
            index=False
        ).encode("utf-8")

        st.dataframe(
            report_data,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            label="⬇️ Download Prediction Report",
            data=csv_report,
            file_name="SolarVision_Prediction_Report.csv",
            mime="text/csv"
        )

        st.success(
            "Your prediction report is ready to download!"
        )


# ==========================================
# PAGE 2: SOLAR DATA ANALYSIS
# ==========================================

elif page == "Solar Data Analysis":

    st.title("📊 Solar Data Analysis")

    st.write(
        "Explore the relationships between environmental "
        "conditions and solar power generation."
    )

    st.divider()

    graph_files = sorted(
        GRAPH_DIR.glob("*.png"),
        reverse=True
    )

    if graph_files:

        for graph_file in graph_files:

            graph_title = (
                graph_file.stem
                .replace("_", " ")
                .title()
            )

            st.subheader(graph_title)

            st.image(
                str(graph_file),
                use_container_width=True
            )

            st.divider()

    else:

        st.warning(
            "No graphs found. Please run graphs/eda.py first."
        )


# ==========================================
# PAGE 3: MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    st.title("📈 Model Performance")

    st.write(
        "Evaluate and compare the performance "
        "of both machine learning models."
    )

    st.divider()

    # ======================================
    # LOAD DATA AND PREPARE TEST SET
    # ======================================

    st.header("Model Evaluation")

    try:

        evaluation_data = pd.read_csv(DATA_PATH)

        # Keep the same chronological order
        evaluation_data = evaluation_data.sort_values(
            by="DATE_TIME"
        ).reset_index(drop=True)

        features = [
            "IRRADIATION",
            "MODULE_TEMPERATURE",
            "AMBIENT_TEMPERATURE",
            "HOUR"
        ]

        X = evaluation_data[features]

        y = evaluation_data["AC_POWER"]

        # Same chronological 80/20 split
        split_index = int(len(evaluation_data) * 0.8)

        X_test = X.iloc[split_index:]

        y_test = y.iloc[split_index:]

        # ======================================
        # MAKE TEST PREDICTIONS
        # ======================================

        lr_predictions = linear_model.predict(X_test)

        rf_predictions = random_forest_model.predict(X_test)

        # ======================================
        # CALCULATE MODEL METRICS
        # ======================================

        def calculate_metrics(actual, predicted):

            mae = mean_absolute_error(
                actual, predicted
            )

            mse = mean_squared_error(
                actual, predicted
            )

            rmse = np.sqrt(mse)

            r2 = r2_score(
                actual, predicted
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

        # ======================================
        # MODEL COMPARISON TABLE
        # ======================================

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
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Lower MAE, MSE and RMSE are better. "
            "An R² score closer to 1 indicates a better fit."
        )

        st.divider()

        # ======================================
        # RANDOM FOREST PERFORMANCE
        # ======================================

        st.header("Random Forest Performance")

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Mean Absolute Error",
                f"{rf_metrics['MAE (W)']:,.2f} W"
            )

        with col2:

            st.metric(
                "Root Mean Squared Error",
                f"{rf_metrics['RMSE (W)']:,.2f} W"
            )

        with col3:

            st.metric(
                "R² Score",
                f"{rf_metrics['R² Score']:.4f}"
            )

        st.caption(
            "R² measures the variation in electricity generation "
            "explained by the model. It is not the same as "
            "percentage prediction accuracy."
        )

        st.divider()

        # ======================================
        # ACTUAL VS PREDICTED GRAPH
        # ======================================

        st.header("Actual vs Predicted Electricity Generation")

        st.write(
            "This graph compares the real electricity generation "
            "with the values predicted by the Random Forest model."
        )

        fig1, ax1 = plt.subplots(figsize=(11, 5))

        # Display first 100 test observations
        ax1.plot(
            np.arange(min(100, len(y_test))),
            y_test.iloc[:100].values,
            label="Actual Electricity Generation",
            linewidth=2
        )

        ax1.plot(
            np.arange(min(100, len(rf_predictions))),
            rf_predictions[:100],
            label="Predicted Electricity Generation",
            linewidth=2
        )

        ax1.set_title(
            "Actual vs Predicted Electricity Generation"
        )

        ax1.set_xlabel("Test Data Readings")

        ax1.set_ylabel("Electricity Generated (Watts)")

        ax1.legend()

        ax1.grid(alpha=0.3)

        fig1.tight_layout()

        st.pyplot(fig1)

        plt.close(fig1)

        st.caption(
            "When both lines are close together, "
            "the model's predictions are closer to the actual values."
        )

        st.divider()

        # ======================================
        # PREDICTION ERROR HISTOGRAM
        # ======================================

        st.header("Prediction Error Distribution")

        st.write(
            "This graph shows how far the Random Forest predictions "
            "are from the actual electricity generation."
        )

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
            label="Zero Prediction Error"
        )

        ax2.set_title("Distribution of Prediction Errors")

        ax2.set_xlabel(
            "Prediction Error (Actual - Predicted) in Watts"
        )

        ax2.set_ylabel("Number of Readings")

        ax2.legend()

        ax2.grid(axis="y", alpha=0.3)

        fig2.tight_layout()

        st.pyplot(fig2)

        plt.close(fig2)

        st.caption(
            "Errors close to zero indicate more accurate predictions. "
            "Positive errors mean the model predicted less than the actual "
            "power; negative errors mean it predicted more."
        )

        st.divider()

        # ======================================
        # FEATURE IMPORTANCE
        # ======================================

        st.header("Random Forest Feature Importance")

        feature_names = features

        importance = random_forest_model.feature_importances_

        importance_data = pd.DataFrame({

            "Feature": feature_names,

            "Importance": importance

        })

        importance_data = importance_data.sort_values(
            by="Importance",
            ascending=True
        )

        st.bar_chart(
            importance_data,
            x="Importance",
            y="Feature",
            horizontal=True,
            height=350
        )

        st.subheader("Feature Importance Values")

        st.dataframe(
            importance_data.sort_values(
                by="Importance",
                ascending=False
            ),
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Feature importance indicates how much the "
            "Random Forest model relied on each input feature. "
            "It does not establish causation."
        )

        st.divider()

        # ======================================
        # DOWNLOAD MODEL EVALUATION REPORT
        # ======================================

        st.header("📥 Download Model Evaluation Report")

        evaluation_report = pd.DataFrame({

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

        evaluation_csv = evaluation_report.to_csv(
            index=False
        ).encode("utf-8")

        st.dataframe(
            evaluation_report,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            label="⬇️ Download Model Evaluation Report",
            data=evaluation_csv,
            file_name="SolarVision_Model_Evaluation.csv",
            mime="text/csv"
        )

        st.divider()

        # ======================================
        # FINAL INFORMATION
        # ======================================

        st.info(
            "Both models are evaluated on the same chronological "
            "80/20 test split. The dataset covers May–June 2020."
        )

        st.caption(
            "SolarVision | Solar Power Prediction and Analysis System"
        )

    except Exception as error:

        st.error(
            f"Unable to calculate model performance: {error}"
        )

        st.write(
            "Check that combined_solar_data.csv and both "
            "trained model files are present in their folders."
        )
