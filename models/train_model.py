import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot  as plt

data = pd.read_csv("../data/combined_solar_data.csv")

# Select input features (X)
X = data[
    [
        "IRRADIATION",
        "MODULE_TEMPERATURE",
        "AMBIENT_TEMPERATURE",
        "HOUR"
    ]
]

# Select target variable (y)
y = data["AC_POWER"]

# Display the selected data
print("\nInput Features (X):")
print(X.head())

print("\nTarget Variable (y):")
print(y.head())

# Check dimensions
print("\nShape of X:", X.shape)
print("Shape of y:", y.shape)


# Split data chronologically: first 80% for training,
# remaining 20% for testing

split_index = int(len(X) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# Display dataset sizes
print("\nTraining and Testing Data:")
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)


# Create Linear Regression model
model = LinearRegression()

# Train the model
model.fit(X_train, y_train)

print("\nLinear Regression Model Trained Successfully!")

joblib.dump(model, "linear_regression_model.pkl")

print("Linear Regression Model Saved Successfully!")

# Make predictions using testing data
y_pred = model.predict(X_test)

# Display actual and predicted values
print("\nPredicted AC Power:")
print(y_pred[:10])

print("\nActual AC Power:")
print(y_test.head(10).values)


# ==========================================
# SOLAR POWER PREDICTION PROJECT
# LINEAR REGRESSION MODEL
# ==========================================

# STEP 1: Import libraries

import pandas as pd
import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score


# STEP 2: Load the processed dataset

data = pd.read_csv("../data/combined_solar_data.csv")

print("Dataset Loaded Successfully!")
print("Dataset Shape:", data.shape)


# STEP 3: Select input features (X)

X = data[
    [
        "IRRADIATION",
        "MODULE_TEMPERATURE",
        "AMBIENT_TEMPERATURE",
        "HOUR"
    ]
]


# STEP 4: Select target variable (y)

y = data["AC_POWER"]


# STEP 5: Split data into training and testing sets

# First 80% for training, remaining 20% for testing

split_index = int(len(X) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]


print("\nTraining and Testing Data:")
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)


# STEP 6: Create Linear Regression model

model = LinearRegression()


# STEP 7: Train the model

model.fit(X_train, y_train)

print("\nLinear Regression Model Trained Successfully!")


# STEP 8: Make predictions

y_pred = model.predict(X_test)


print("\nFirst 10 Predicted AC Power Values:")
print(y_pred[:10])

print("\nFirst 10 Actual AC Power Values:")
print(y_test.head(10).values)


# STEP 9: Evaluate the model

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)


# STEP 10: Display evaluation results

print("\n========== MODEL EVALUATION ==========")

print("Mean Absolute Error (MAE):", mae)

print("Mean Squared Error (MSE):", mse)

print("Root Mean Squared Error (RMSE):", rmse)

print("R2 Score:", r2)

print("======================================")

# Actual vs Predicted Power Graph

plt.figure(figsize=(10, 5))

plt.plot(y_test.values[:100], label="Actual AC Power")
plt.plot(y_pred[:100], label="Predicted AC Power")

plt.xlabel("Test Data Samples")
plt.ylabel("AC Power (W)")
plt.title("Actual vs Predicted Solar Power - linear regression")

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()