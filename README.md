 ☀️ SolarVision – Solar Power Prediction and Analysis System

SolarVision is a machine learning-based project developed to analyze solar power generation data and predict electricity output using environmental and solar-related parameters.

The project uses Python, data analysis, and machine learning techniques to understand how sunlight and temperature affect solar energy generation. It also provides an interactive web application through Streamlit, where users can enter environmental values and generate power predictions.

🌐 **Live Application:** [Open SolarVision](https://solarvision-ekfqh8v4pobyqdciysshzn.streamlit.app/)

---

## 🎯 Project Objectives

- Analyze solar power generation data.
- Understand the relationship between sunlight, temperature, and electricity production.
- Visualize solar energy generation patterns through graphs.
- Develop machine learning models to predict AC power output.
- Compare Linear Regression and Random Forest performance.
- Build an interactive web application for solar power prediction.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data handling and preprocessing |
| NumPy | Numerical computations |
| Matplotlib | Data visualization |
| Scikit-learn | Machine learning models |
| Joblib | Saving and loading trained models |
| Streamlit | Interactive web application |
| GitHub | Project version control and storage |

## 📊 Dataset

The project uses the **Solar Power Generation Data** dataset.

It contains two main types of information:

**1. Solar Generation Data**
- DC Power
- AC Power
- Daily Yield
- Total Yield
- Date and Time

**2. Weather Sensor Data**
- Ambient Temperature
- Module Temperature
- Irradiation
- Date and Time

The generation and weather datasets are cleaned, processed, and combined using their date, time, and plant ID.

The current model uses data from Plant 1, covering May and June 2020.

## ⚙️ Project Methodology

The project follows these steps:

1. **Data Collection:** Import solar generation and weather sensor datasets.
2. **Data Preprocessing:** Clean the data, convert timestamps, group generation readings, and merge datasets.
3. **Exploratory Data Analysis:** Study patterns and relationships using graphs and statistical analysis.
4. **Model Training:** Train Linear Regression and Random Forest models.
5. **Model Evaluation:** Compare model performance using MAE, MSE, RMSE, and R².
6. **Web Application:** Integrate the trained models into Streamlit for interactive predictions.

## 🤖 Machine Learning Models

Two regression models were developed:

- **Linear Regression:** Used as a baseline model to understand the relationship between input variables and solar power output.
- **Random Forest Regression:** Used to capture more complex relationships and improve prediction performance.

### Input Features

The models use four input features:

- Irradiation
- Module Temperature
- Ambient Temperature
- Hour of the Day

**Target Variable:** AC Power (Watts)

## 📈 Model Performance

The models were evaluated using a chronological 80/20 training and testing split.

| Evaluation Metric | Linear Regression | Random Forest |
|---|---:|---:|
| MAE | 502.60 W | 245.33 W |
| MSE | 646,919.65 | 277,107.77 |
| RMSE | 804.31 W | 526.41 W |
| R² Score | 0.9898 | 0.9956 |

**Result:** Random Forest performed better on the selected test dataset, achieving a lower prediction error and a higher R² score.

*Note: R² represents the proportion of variation explained by the model. It should not be interpreted as prediction accuracy. These results are based on the available Plant 1 dataset and do not guarantee performance on other plants or seasons.*

## 📉 Exploratory Data Analysis

The project includes visualizations to understand solar energy patterns, including:

- Relationship between sunlight and electricity generation.
- Effect of solar panel temperature on power output.
- Average electricity generation at different hours.
- Correlation between solar measurements.
- Distribution of irradiation, temperatures, AC power, and DC power.

## 💻 Streamlit Application Features

SolarVision provides three main sections:

**1. Home & Prediction**
- Enter environmental parameters.
- Select a machine learning model.
- Generate solar power predictions.
- Compare model predictions.
- View prediction summaries and download results.

**2. Solar Data Analysis**
- Explore graphs generated from the dataset.
- Understand solar power generation trends.
- Examine relationships between environmental conditions and electricity output.

**3. Model Performance**
- Compare model evaluation metrics.
- View actual versus predicted values.
- Analyze prediction errors.
- Explore Random Forest feature importance.
- Download the model evaluation report.

## 📁 Project Structure

```text
SolarVision/
│
├── data/
│   ├── Plant_1_Generation_Data.csv
│   ├── Plant_1_Weather_Sensor_Data.csv
│   └── combined_solar_data.csv
│
├── graphs/
│   ├── eda.py
│   └── generated_graphs/
│
├── models/
│   ├── train_model.py
│   ├── random_forest.py
│   ├── linear_regression_model.pkl
│   └── random_forest_model.pkl
│
├── prepare_data.py
├── appmain.py
├── requirements.txt
└── README.md
```

## 🚀 How to Run the Project Locally

**Step 1: Clone the repository**

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

**Step 2: Open the project folder**

```bash
cd SolarVision
```

**Step 3: Install the required libraries**

```bash
pip install -r requirements.txt
```

**Step 4: Run the Streamlit application**

```bash
python -m streamlit run appmain.py
```

The application will open in your browser.

## 🔮 Future Improvements

- Train models using data from multiple solar power plants.
- Include more environmental parameters where available.
- Test model performance across different seasons and years.
- Explore additional machine learning algorithms.
- Improve prediction performance using larger datasets.

## 👩‍💻 Project Information

**Project Name:** SolarVision – Solar Power Prediction and Analysis System

**Domain:** Machine Learning, Data Analysis, Renewable Energy

**Developed Using:** Python and Streamlit

**Purpose:** Academic / Engineering Project

---

*SolarVision explores how data analysis and
