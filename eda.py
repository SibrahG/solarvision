
import pandas as pd
import matplotlib.pyplot as plt
import os

# ==========================================
# 1. LOAD THE DATASET
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(
    BASE_DIR, "..", "data", "combined_solar_data.csv"
)

GRAPH_DIR = BASE_DIR

data = pd.read_csv(DATA_PATH)

data["DATE_TIME"] = pd.to_datetime(data["DATE_TIME"])
data["DATE"] = pd.to_datetime(data["DATE"])

print("\n========== SOLAR DATASET ==========")
print(data.head())
print(data.info())


# ==========================================
# 2. GRAPH 1: SUNLIGHT VS ELECTRICITY
# ==========================================

plt.figure(figsize=(9, 5))

plt.scatter(
    data["IRRADIATION"],
    data["AC_POWER"],
    alpha=0.5
)

plt.title("How Sunlight Affects Electricity Generation")
plt.xlabel("Amount of Sunlight")
plt.ylabel("Electricity Generated (Watts)")
plt.grid(True)

plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, "1_sunlight_vs_electricity.png"))
plt.show()
plt.close()


# ==========================================
# 3. GRAPH 2: PANEL TEMPERATURE VS ELECTRICITY
# ==========================================

plt.figure(figsize=(9, 5))

plt.scatter(
    data["MODULE_TEMPERATURE"],
    data["AC_POWER"],
    alpha=0.5
)

plt.title("How Solar Panel Temperature Affects Power Generation")
plt.xlabel("Solar Panel Temperature (°C)")
plt.ylabel("Electricity Generated (Watts)")
plt.grid(True)

plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, "2_panel_temperature_vs_electricity.png"))
plt.show()
plt.close()


# ==========================================
# 4. GRAPH 3: ELECTRICITY THROUGHOUT THE DAY
# ==========================================

hourly_power = data.groupby("HOUR")["AC_POWER"].mean()

plt.figure(figsize=(10, 5))

plt.bar(
    hourly_power.index,
    hourly_power.values
)

plt.title("Electricity Generated at Different Times of the Day")
plt.xlabel("Time of Day (Hours)")
plt.ylabel("Average Electricity Generated (Watts)")
plt.xticks(range(0, 24))
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, "3_electricity_by_hour.png"))
plt.show()
plt.close()

print("\nHighest average electricity generation:")
print("Hour:", hourly_power.idxmax())
print("Average Power:", round(hourly_power.max(), 2), "Watts")


# ==========================================
# 5. GRAPH 4: CORRELATION HEATMAP
# ==========================================

columns = [
    "AMBIENT_TEMPERATURE",
    "MODULE_TEMPERATURE",
    "IRRADIATION",
    "DC_POWER",
    "AC_POWER"
]

correlation = data[columns].corr()

plt.figure(figsize=(9, 6))

plt.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)

plt.colorbar(label="Relationship Strength")

plt.xticks(
    range(len(columns)),
    [
        "Outside Temp.",
        "Panel Temp.",
        "Sunlight",
        "DC Power",
        "AC Power"
    ],
    rotation=30,
    ha="right"
)

plt.yticks(
    range(len(columns)),
    [
        "Outside Temp.",
        "Panel Temp.",
        "Sunlight",
        "DC Power",
        "AC Power"
    ]
)

plt.title("Relationship Between Solar Energy Measurements")

for i in range(len(columns)):
    for j in range(len(columns)):
        plt.text(
            j, i,
            f"{correlation.iloc[i, j]:.2f}",
            ha="center",
            va="center",
            color="black"
        )

plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, "4_relationship_heatmap.png"))
plt.show()
plt.close()

print("\n========== CORRELATION VALUES ==========")
print(correlation)


# ==========================================
# 6. HISTOGRAMS
# ==========================================

# Each histogram shows how frequently values
# fall within different ranges.

histogram_settings = [
    {
        "column": "IRRADIATION",
        "title": "Sunlight Levels Recorded",
        "xlabel": "Amount of Sunlight"
    },

    {
        "column": "MODULE_TEMPERATURE",
        "title": "Solar Panel Temperature Distribution",
        "xlabel": "Panel Temperature (°C)"
    },

    {
        "column": "AMBIENT_TEMPERATURE",
        "title": "Outside Temperature Distribution",
        "xlabel": "Outside Temperature (°C)"
    },

    {
        "column": "AC_POWER",
        "title": "Electricity Generation Distribution",
        "xlabel": "Electricity Generated (Watts)"
    },

    {
        "column": "DC_POWER",
        "title": "Solar Panel Power Distribution",
        "xlabel": "Solar Panel Power (Watts)"
    }
]

for graph in histogram_settings:

    plt.figure(figsize=(9, 5))

    plt.hist(
        data[graph["column"]],
        bins=30,
        edgecolor="black",
        alpha=0.7
    )

    plt.title(graph["title"])
    plt.xlabel(graph["xlabel"])
    plt.ylabel("Number of Readings")

    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    filename = graph["column"].lower() + "_histogram.png"

    plt.savefig(os.path.join(GRAPH_DIR, filename))

    plt.show()
    plt.close()


# ==========================================
# 7. FINAL MESSAGE
# ==========================================

print("\n======================================")
print("SOLAR DATA ANALYSIS COMPLETED!")
print("Total graphs generated: 9")
print("All graphs saved in the graphs folder.")
print("======================================")
