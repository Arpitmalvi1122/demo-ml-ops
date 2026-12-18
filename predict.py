import joblib
import pandas as pd

# Load model
model = joblib.load("model.pkl")

# New input
new_data = pd.DataFrame({
    "hours": [9]
})

# Prediction
result = model.predict(new_data)

print("Predicted Marks:", result[0])