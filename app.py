
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Locate the models folder
BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR / "models"

# Load trained models
linear_model = joblib.load(MODEL_DIR / "linear_regression_model.pkl")
random_forest_model = joblib.load(MODEL_DIR / "random_forest_model.pkl")

# Page configuration
st.set_page_config(
    page_title="Solar Power Prediction",
    page_icon="☀️",
    layout="wide"
)

# Main heading
st.title("☀️ Solar Power Prediction System")

st.write(
    "Predict solar power generation using Machine Learning."
)

st.divider()

# Input section
st.header("Enter Environmental Conditions")

col1, col2 = st.columns(2)

with col1:
    irradiation = st.number_input(
        "Irradiation",
        min_value=0.0,
        value=0.5,
        step=0.01
    )

    module_temp = st.number_input(
        "Module Temperature (°C)",
        value=35.0,
        step=0.5
    )

with col2:
    ambient_temp = st.number_input(
        "Ambient Temperature (°C)",
        value=25.0,
        step=0.5
    )

    hour = st.number_input(
        "Hour of the Day",
        min_value=0,
        max_value=23,
        value=12
    )

# Model selection
st.divider()
st.header("Choose Machine Learning Model")

model_choice = st.selectbox(
    "Select a prediction model:",
    ["Linear Regression", "Random Forest"]
)

# Prediction button
if st.button("Predict Solar Power", type="primary"):

    input_data = pd.DataFrame(
        [[irradiation, module_temp, ambient_temp, hour]],
        columns=[
            "IRRADIATION",
            "MODULE_TEMPERATURE",
            "AMBIENT_TEMPERATURE",
            "HOUR"
        ]
    )

    if model_choice == "Linear Regression":
        prediction = linear_model.predict(input_data)[0]
    else:
        prediction = random_forest_model.predict(input_data)[0]

    st.success("Prediction Generated Successfully!")

    st.metric(
        label="Predicted AC Power",
        value=f"{prediction:,.2f} W"
    )

# EDA Visualizations

st.divider()
st.header("Solar Data Analysis")

graph_files = list((BASE_DIR / "graphs").glob("*.png"))

if graph_files:
    for graph in graph_files:
        st.subheader(graph.stem.replace("_", " ").title())
        st.image(str(graph), use_container_width=True)
else:
    st.info("No graph images found in the graphs folder.")


# Model Performance Comparison

st.divider()
st.header("Machine Learning Model Comparison")

comparison_data = pd.DataFrame({
    "Evaluation Metric": ["MAE (W)", "MSE (W²)", "RMSE (W)", "R² Score"],
    "Linear Regression": [
        502.6039,
        646919.6513,
        804.3132,
        0.9898
    ],
    "Random Forest": [
        245.3333,
        277107.7651,
        526.4103,
        0.9956
    ]
})

st.dataframe(
    comparison_data,
    use_container_width=True,
    hide_index=True
)

st.subheader("Model Performance")

st.write(
    "Random Forest achieved lower prediction errors "
    "and a higher R² score than Linear Regression."
)

st.success(
    "Random Forest performed better on our test dataset."
)
