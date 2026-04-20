import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Ensure output directory exists
os.makedirs("outputs", exist_ok=True)

# Load dataset (sample for performance)
df = pd.read_csv("data/nyc_tlc_yellow_2024_01.csv", nrows=5000)
df.to_csv("outputs/sample_data.csv", index=False)  # Save sample for reference

# Select relevant columns and clean data
df = df[['tpep_pickup_datetime', 'trip_distance', 'fare_amount']].dropna()
df = df[(df['trip_distance'] > 0) & (df['fare_amount'] > 0)]

# Feature engineering
df['pickup_hour'] = pd.to_datetime(df['tpep_pickup_datetime']).dt.hour
df['pickup_day'] = pd.to_datetime(df['tpep_pickup_datetime']).dt.dayofweek

# Model training
X = df[['trip_distance', 'pickup_hour', 'pickup_day']]
y = df['fare_amount']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = LinearRegression()
model.fit(X_train, y_train)

# Save trained model
joblib.dump(model, "outputs/cab_fare_model.pkl")

# Visualization: Fare vs Distance
plt.figure()
sns.scatterplot(x=X_test['trip_distance'], y=y_test)
plt.title("Fare vs Distance")
plt.savefig("outputs/fare_vs_distance.png")
plt.close()

# Visualization: Average fare by hour
hourly = df.groupby('pickup_hour')['fare_amount'].mean()
plt.figure()
hourly.plot(kind='bar')
plt.title("Average Fare by Hour")
plt.savefig("outputs/avg_fare_by_hour.png")
plt.close()

# Visualization: Correlation heatmap
plt.figure()
sns.heatmap(df[['trip_distance', 'fare_amount', 'pickup_hour']].corr(), annot=True)
plt.title("Correlation Heatmap")
plt.savefig("outputs/correlation_heatmap.png")
plt.close()

print("Model and visualizations generated successfully.")