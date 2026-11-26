
import joblib
import pandas as pd
import numpy as np
import json

# Load trained model
model = joblib.load("chain_reaction_model.joblib")

# Load model metadata
with open("model_metadata.json", "r") as file:
    metadata = json.load(file)

threshold = metadata["threshold"]

print("Model loaded successfully!")
print("Classification threshold:", threshold)

# Sample machine operating conditions
sample = pd.DataFrame({
    "Type": ["M"],
    "Air temperature [K]": [302.0],
    "Process temperature [K]": [310.9],
    "Rotational speed [rpm]": [1456],
    "Torque [Nm]": [47.2],
    "Tool wear [min]": [54]
})

# Feature engineering
sample["Temperature Difference [K]"] = (
    sample["Process temperature [K]"]
    - sample["Air temperature [K]"]
)

sample["Mechanical Power [W]"] = (
    sample["Torque [Nm]"]
    * sample["Rotational speed [rpm]"]
    * 2 * np.pi / 60
)

sample["Wear Torque Interaction"] = (
    sample["Tool wear [min]"]
    * sample["Torque [Nm]"]
)

# Generate prediction
risk_score = model.predict_proba(sample)[0][1]

prediction = (
    "Failure Alert"
    if risk_score >= threshold
    else "Below Alert Threshold"
)

print("\nCHAIN REACTION - MODEL TEST")
print("-" * 40)
print(f"Risk score: {risk_score:.4f}")
print(f"Risk score (%): {risk_score * 100:.2f}%")
print(f"Prediction: {prediction}")

print("\nLocal model inference successful!")
