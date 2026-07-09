
# =========================================================
# RESTAURANT DATA ANALYSIS & MACHINE LEARNING PROJECT
# =========================================================

# =========================
# 1. IMPORT LIBRARIES
# =========================
import pickle
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import folium

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# =========================
# 2. LOAD DATASET
# =========================

df = pd.read_csv("../data/Dataset.csv")

# =========================================================
# TASK 1 : DATA EXPLORATION & PREPROCESSING
# =========================================================
# First 5 rows
print(df.head())

# Shape
print("\nDataset Shape:")
print(df.shape)

# Column names
print("\nColumns:")
print(df.columns)

# Dataset info
print("\nDataset Info:")
print(df.info())

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Fill missing values
df['Cuisines'] = df['Cuisines'].fillna('Unknown')

# Remove duplicates
df.drop_duplicates(inplace=True)

# Data types
print("\nData Types:")
print(df.dtypes)

# Statistical summary
print("\nStatistical Summary:")
print(df.describe())

# Aggregate rating distribution
print("\nAggregate Rating Counts:")
print(df['Aggregate rating'].value_counts())

# Histogram
plt.figure(figsize=(8,5))

sns.histplot(df['Aggregate rating'], bins=20, kde=True)

plt.title("Distribution of Aggregate Ratings")

plt.show()

# =========================================================
# TASK 2 : DESCRIPTIVE ANALYSIS
# =========================================================
# Mean
print("\nMean Rating:")
print(df['Aggregate rating'].mean())

# Median
print("\nMedian Rating:")
print(df['Aggregate rating'].median())

# Standard deviation
print("\nStandard Deviation:")
print(df['Aggregate rating'].std())

# Country distribution
print("\nCountry Distribution:")
print(df['Country Code'].value_counts())

# Top cities
top_cities = df['City'].value_counts().head(10)

print("\nTop Cities:")
print(top_cities)

# Plot top cities
plt.figure(figsize=(12,6))

sns.barplot(
    x=top_cities.index,
    y=top_cities.values
)

plt.xticks(rotation=45)

plt.title("Top Cities")

plt.show()

# Top cuisines
top_cuisines = df['Cuisines'].value_counts().head(10)

print("\nTop Cuisines:")
print(top_cuisines)

# Plot top cuisines
plt.figure(figsize=(12,6))

sns.barplot(
    x=top_cuisines.values,
    y=top_cuisines.index
)

plt.title("Top Cuisines")

plt.show()

# =========================================================
# TASK 3 : GEOSPATIAL ANALYSIS
# =========================================================

print("\n================ TASK 3 =================")

# Create map
restaurant_map = folium.Map(
    location=[
        df['Latitude'].mean(),
        df['Longitude'].mean()
    ],
    zoom_start=5
)

# Add markers
for index, row in df.head(100).iterrows():

    folium.Marker(
        location=[
            row['Latitude'],
            row['Longitude']
        ],
        popup=row['Restaurant Name']
    ).add_to(restaurant_map)

# Save map
os.makedirs("../outputs", exist_ok=True)
restaurant_map.save("../outputs/restaurant_map.html")

print("\nMap saved as ../outputs/restaurant_map.html")

# Scatter plot
plt.figure(figsize=(10,6))

sns.scatterplot(
    x='Longitude',
    y='Latitude',
    hue='Aggregate rating',
    data=df
)

plt.title("Location vs Rating")

plt.show()

# =========================================================
# TASK 4 : TABLE BOOKING & ONLINE DELIVERY
# =========================================================

print("\n================ TASK 4 =================")

# Clean categorical columns
df['Has Table booking'] = df[
    'Has Table booking'
].astype(str).str.strip()

df['Has Online delivery'] = df[
    'Has Online delivery'
].astype(str).str.strip()

# Table booking percentage
table_booking_percent = (
    df['Has Table booking']
    .value_counts(normalize=True) * 100
)

print("\nTable Booking Percentage:")
print(table_booking_percent)

# Online delivery percentage
online_delivery_percent = (
    df['Has Online delivery']
    .value_counts(normalize=True) * 100
)

print("\nOnline Delivery Percentage:")
print(online_delivery_percent)

# Average rating by table booking
table_rating = df.groupby(
    'Has Table booking'
)['Aggregate rating'].mean()

print("\nAverage Rating by Table Booking:")
print(table_rating)

# Delivery vs price range
delivery_price = pd.crosstab(
    df['Price range'],
    df['Has Online delivery']
)

print("\nOnline Delivery vs Price Range:")
print(delivery_price)

# =========================================================
# TASK 5 : PRICE RANGE ANALYSIS
# =========================================================

print("\n================ TASK 5 =================")

# Most common price range
most_common_price = df['Price range'].mode()

print("\nMost Common Price Range:")
print(most_common_price)

# Average rating by price range
avg_rating = df.groupby(
    'Price range'
)['Aggregate rating'].mean()

print("\nAverage Rating by Price Range:")
print(avg_rating)

# Rating color analysis
color_rating = df.groupby(
    'Rating color'
)['Aggregate rating'].mean()

print("\nAverage Rating by Rating Color:")
print(color_rating)

# Plot
plt.figure(figsize=(10,6))

sns.barplot(
    x=color_rating.index,
    y=color_rating.values
)

plt.title("Average Rating by Color")

plt.show()

# =========================================================
# TASK 6 : FEATURE ENGINEERING
# =========================================================

print("\n================ TASK 6 =================")

# Restaurant name length
df['Restaurant Name Length'] = df[
    'Restaurant Name'
].apply(len)

# Address length
df['Address Length'] = df[
    'Address'
].apply(len)

# Number of cuisines
df['Number of Cuisines'] = df[
    'Cuisines'
].apply(lambda x: len(str(x).split(',')))

# Encode categorical columns
df['Has Table booking'] = df[
    'Has Table booking'
].map({
    'Yes':1,
    'No':0
})

df['Has Online delivery'] = df[
    'Has Online delivery'
].map({
    'Yes':1,
    'No':0
})

# Fill missing values
df['Has Table booking'] = df[
    'Has Table booking'
].fillna(0)

df['Has Online delivery'] = df[
    'Has Online delivery'
].fillna(0)

print("\nFeature Engineering Completed")

# =========================================================
# TASK 7 : PREDICTIVE MODELING
# =========================================================

print("\n================ TASK 7 =================")

# Features
X = df[[
    'Votes',
    'Price range',
    'Has Table booking',
    'Has Online delivery',
    'Restaurant Name Length',
    'Address Length',
    'Number of Cuisines'
]]

# Target
y = df['Aggregate rating']

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -------------------------
# Random Forest
# -------------------------

rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_predictions = rf_model.predict(X_test)

rf_r2 = r2_score(y_test, rf_predictions)

print("\nRandom Forest R2 Score:")
print(rf_r2)

# model
import os
os.makedirs("../model", exist_ok=True)

with open("../model/rf_model.pkl", "wb") as f:
    pickle.dump(rf_model, f)

# Comparison table
comparison = pd.DataFrame({
    "Model": ["Random Forest"],
    "R2 Score": [rf_r2]
})

print("\nModel Comparison:")
print(comparison)

# Plot
plt.figure(figsize=(8,5))

sns.barplot(
    x='Model',
    y='R2 Score',
    data=comparison
)

plt.title("Model Comparison")

plt.show()

# =========================================================
# TASK 8 : CUSTOMER PREFERENCE ANALYSIS
# =========================================================

print("\n================ TASK 8 =================")

# Cuisine rating
cuisine_rating = df.groupby(
    'Cuisines'
)['Aggregate rating'].mean()

top_rated_cuisines = cuisine_rating.sort_values(
    ascending=False
).head(10)

print("\nTop Rated Cuisines:")
print(top_rated_cuisines)

# Plot
plt.figure(figsize=(12,6))

sns.barplot(
    x=top_rated_cuisines.values,
    y=top_rated_cuisines.index
)

plt.title("Top Rated Cuisines")

plt.show()

# Popular cuisines
cuisine_votes = df.groupby(
    'Cuisines'
)['Votes'].sum()

popular_cuisines = cuisine_votes.sort_values(
    ascending=False
).head(10)

print("\nMost Popular Cuisines:")
print(popular_cuisines)

# Plot
plt.figure(figsize=(12,6))

sns.barplot(
    x=popular_cuisines.values,
    y=popular_cuisines.index
)

plt.title("Most Popular Cuisines")

plt.show()

# =========================================================
# TASK 9 : DATA VISUALIZATION
# =========================================================

print("\n================ TASK 9 =================")

sns.set_style("whitegrid")

# Histogram
plt.figure(figsize=(10,6))

sns.histplot(
    df['Aggregate rating'],
    bins=20,
    kde=True
)

plt.title("Distribution of Ratings")

plt.show()

# Countplot
plt.figure(figsize=(12,6))

sns.countplot(
    x='Aggregate rating',
    data=df
)

plt.xticks(rotation=90)

plt.title("Rating Counts")

plt.show()

# Scatterplot
plt.figure(figsize=(10,6))

sns.scatterplot(
    x='Votes',
    y='Aggregate rating',
    data=df
)

plt.title("Votes vs Ratings")

plt.show()

# Boxplot
plt.figure(figsize=(8,6))

sns.boxplot(
    x='Price range',
    y='Aggregate rating',
    data=df
)

plt.title("Price Range vs Rating")

plt.show()

# Correlation heatmap
numerical_cols = df.select_dtypes(
    include=['int64','float64']
)

correlation = numerical_cols.corr()

plt.figure(figsize=(14,10))

sns.heatmap(
    correlation,
    annot=True,
    cmap='coolwarm'
)

plt.title("Correlation Heatmap")

plt.show()

print("\n================ PROJECT COMPLETED =================")
print("All 9 Tasks Executed Successfully")