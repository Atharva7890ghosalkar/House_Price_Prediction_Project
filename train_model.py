import pandas as pd
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load dataset
df = pd.read_csv("Dataset/Housing.csv")

# Select features and target
X = df[["area", "bedrooms", "bathrooms", "stories"]]
y = df["price"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Create Model folder if not exists
os.makedirs("Model", exist_ok=True)

# Save model
with open("Model/house_price_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Model trained and saved at Model/house_price_model.pkl")
