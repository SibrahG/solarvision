
import pandas as pd

# ==========================================
# 1. LOAD DATASETS
# ==========================================

generation = pd.read_csv("data/Plant_1_Generation_Data.csv")
weather = pd.read_csv("data/Plant_1_Weather_Sensor_Data.csv")

print("Generation Data:")
print(generation.head())

print("\nWeather Data:")
print(weather.head())


# ==========================================
# 2. CONVERT DATE_TIME INTO DATETIME FORMAT
# ==========================================

generation["DATE_TIME"] = pd.to_datetime(
    generation["DATE_TIME"],
    format="%d-%m-%Y %H:%M"
)

weather["DATE_TIME"] = pd.to_datetime(
    weather["DATE_TIME"],
    format="%Y-%m-%d %H:%M:%S"
)


# ==========================================
# 3. GROUP GENERATION DATA
# ==========================================

generation_grouped = generation.groupby(
    ["DATE_TIME", "PLANT_ID"]
).agg({
    "DC_POWER": "sum",
    "AC_POWER": "sum"
}).reset_index()

print("\nGrouped Generation Data:")
print(generation_grouped.head(10))

print("\nOriginal generation rows:", len(generation))
print("Grouped generation rows:", len(generation_grouped))


# ==========================================
# 4. CHECK DUPLICATE TIMESTAMPS
# ==========================================

print("\nWeather duplicate timestamps:")
print(weather.duplicated(subset=["DATE_TIME", "PLANT_ID"]).sum())

print("\nGeneration duplicate timestamps:")
print(generation_grouped.duplicated(
    subset=["DATE_TIME", "PLANT_ID"]
).sum())


# ==========================================
# 5. MERGE WEATHER AND GENERATION DATA
# ==========================================

combined_data = pd.merge(
    weather,
    generation_grouped,
    on=["DATE_TIME", "PLANT_ID"],
    how="inner"
)

print("\nCombined Solar Dataset:")
print(combined_data.head(10))

print("\nCombined Dataset Shape:")
print(combined_data.shape)


# ==========================================
# 6. CHECK MISSING VALUES
# ==========================================

print("\nMissing Values:")
print(combined_data.isnull().sum())


# ==========================================
# 7. EXTRACT TIME INFORMATION
# ==========================================

combined_data["HOUR"] = combined_data["DATE_TIME"].dt.hour

combined_data["DATE"] = combined_data["DATE_TIME"].dt.date

combined_data["MONTH"] = combined_data["DATE_TIME"].dt.month

print("\nExtracted Time Information:")
print(combined_data[
    ["DATE_TIME", "DATE", "HOUR", "MONTH"]
].head())


# ==========================================
# 8. DATASET INFORMATION
# ==========================================

print("\nDataset Information:")
combined_data.info()


# ==========================================
# 9. STATISTICAL SUMMARY
# ==========================================

print("\nNumerical Statistical Summary:")

print(combined_data[
    [
        "AMBIENT_TEMPERATURE",
        "MODULE_TEMPERATURE",
        "IRRADIATION",
        "DC_POWER",
        "AC_POWER"
    ]
].describe())


# ==========================================
# 10. DATE AND TIME RANGE
# ==========================================

print("\nDataset Time Range:")
print("Starting Date:", combined_data["DATE_TIME"].min())
print("Ending Date:", combined_data["DATE_TIME"].max())

print("\nUnique Days:", combined_data["DATE"].nunique())


# ==========================================
# 11. SAVE PROCESSED DATASET
# ==========================================

combined_data.to_csv(
    "data/combined_solar_data.csv",
    index=False
)

print("\nCombined dataset saved successfully!")