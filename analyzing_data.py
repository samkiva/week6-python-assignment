# analyzing_data.py
"""
Assignment: Analyzing Data with Pandas and Visualizing Results with Matplotlib
Author: Kivairu Samuel
"""

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

# ------------------------------
# Task 1: Load and Explore the Dataset
# ------------------------------
try:
    # Load iris dataset from sklearn
    iris = load_iris(as_frame=True)
    df = iris.frame
    print("✅ Dataset loaded successfully!\n")
except Exception as e:
    print("❌ Error loading dataset:", e)
    exit()

# Show first rows
print("First 5 rows of dataset:")
print(df.head(), "\n")

# Dataset info
print("Dataset info:")
print(df.info(), "\n")

# Check missing values
print("Missing values per column:")
print(df.isnull().sum(), "\n")

# Clean data (if missing existed, but iris has none)
df = df.dropna()

# ------------------------------
# Task 2: Basic Data Analysis
# ------------------------------
# Basic statistics
print("Basic statistics:")
print(df.describe(), "\n")

# Group by target/species
species_avg = df.groupby("target").mean(numeric_only=True)
print("Average values per species (grouped by target code):")
print(species_avg, "\n")

# Map target codes to species names
df["species"] = df["target"].map(dict(enumerate(iris.target_names)))

species_avg_named = df.groupby("species").mean(numeric_only=True)
print("Average values per species (named):")
print(species_avg_named, "\n")
# ------------------------------
# Task 3: Data Visualization
# ------------------------------
# 4 different types of plots using matplotlib

# 1. Line chart – sepal length cumulative mean
df["cumulative_mean"] = df["sepal length (cm)"].expanding().mean()
plt.figure(figsize=(8, 5))
plt.plot(df.index, df["cumulative_mean"], label="Cumulative Mean Sepal Length")
plt.title("Line Chart: Cumulative Mean Sepal Length")
plt.xlabel("Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.tight_layout()
plt.show()

# 2. Bar chart – avg petal length per species
avg_petal = df.groupby("species")["petal length (cm)"].mean()
plt.figure(figsize=(6, 4))
avg_petal.plot(kind="bar", color=["skyblue", "lightgreen", "salmon"])
plt.title("Bar Chart: Average Petal Length per Species")
plt.ylabel("Average Petal Length (cm)")
plt.xlabel("Species")
plt.tight_layout()
plt.show()

# 3. Histogram – sepal width distribution
plt.figure(figsize=(6, 4))
plt.hist(df["sepal width (cm)"], bins=20, color="purple", alpha=0.7)
plt.title("Histogram: Sepal Width Distribution")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# 4. Scatter plot – sepal length vs petal length
plt.figure(figsize=(7, 5))
for species in df["species"].unique():
    subset = df[df["species"] == species]
    plt.scatter(subset["sepal length (cm)"], subset["petal length (cm)"], label=species)
plt.title("Scatter Plot: Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend()
plt.tight_layout()
plt.show()
