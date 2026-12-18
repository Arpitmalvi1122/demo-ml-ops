import pandas as pd
import joblib

from sklearn.linear_model import LinearRegression

# Load dataset
df = pd.read_csv("data.csv")

# Separate X and Y
X = df[["hours"]]
y = df["marks"]

# Create model
model = LinearRegression()

# Train model
model.fit(X, y)

# Save model
joblib.dump(model, "model.pkl")

print("Model trained successfully!")