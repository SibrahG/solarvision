import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# Load dataset
data = pd.read_csv("../data/combined_solar_data.csv")


data["DATE_TIME"] = pd.to_datetime(data["DATE_TIME"])

print("Is data in chronological order?")
print(data["DATE_TIME"].is_monotonic_increasing)

# Select input features
X = data[
    [
        "IRRADIATION",
        "MODULE_TEMPERATURE",
        "AMBIENT_TEMPERATURE",
        "HOUR"
    ]
]

# Select target
y = data["AC_POWER"]

# Split data chronologically
split_index = int(len(X) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# Create Random Forest model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

# Train the model
model.fit(X_train, y_train)


print("Random Forest Model Trained Successfully!")

joblib.dump(model, "random_forest_model.pkl")

print("Random Forest Model Saved Successfully!")

# Make predictions
y_pred = model.predict(X_test)

# Feature Importance Analysis

importance = model.feature_importances_

feature_names = X.columns

plt.figure(figsize=(8, 5))

plt.barh(feature_names, importance)

plt.xlabel("Importance Score")
plt.ylabel("Input Features")
plt.title("Feature Importance - Random Forest")

plt.tight_layout()
plt.show()

importance = model.feature_importances_
print("\nFeature Importance Scores:")

for name, score in zip(feature_names, importance):
    print(name, ":", score)

# Evaluate the model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

# Display results
print("\n========== RANDOM FOREST EVALUATION ==========")

print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

# Actual vs Predicted Power Graph

plt.figure(figsize=(10, 5))

plt.plot(y_test.values[:100], label="Actual AC Power")
plt.plot(y_pred[:100], label="Predicted AC Power")

plt.xlabel("Test Data Samples")
plt.ylabel("AC Power (W)")
plt.title("Actual vs Predicted Solar Power - Random Forest")

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()