from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import pandas as pd
import joblib


# 1. Load dataset & prepare features (X) and target (y)
print("Loading dataset...")
data = fetch_california_housing()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

print(f"total records: {X.shape[0]}")

# print("Dataset loaded.")
# print("Shape of features (X):", X.shape)
# print("Shape of target (y):", y.shape)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# print(f"Training records: {X_train.shape[0]}")
# print(f"Testing records: {X_test.shape[0]}")

#train a model
print("Model trained.")


model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train) 


y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

# print(f"Mean Absolute Error: {mae}")
# print(f"R-squared: {r2}")

print(f"average error: ${mae * 100000:,.0f}")
print(f"R-squared: {r2}")

print("Model saved as house_model.joblib")
print("Features saved as house_features.joblib")

joblib.dump(model, "house_model.joblib")
joblib.dump(list(X.columns), "house_features.joblib")



