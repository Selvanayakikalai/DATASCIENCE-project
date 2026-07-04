import pandas as pd
from sklearn.tree import DecisionTreeClassifier
import joblib

# Load dataset
data = pd.read_csv("data/disaster_data.csv")

# Input features
X = data[["temperature", "humidity", "rainfall", "wind_speed"]]

# Output
y = data["risk"]

# Train model
model = DecisionTreeClassifier()
model.fit(X, y)

# Save model
joblib.dump(model, "disaster_model.pkl")

print("✅ Machine Learning Model Trained Successfully!")