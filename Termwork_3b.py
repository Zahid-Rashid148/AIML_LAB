import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load Dataset
data = pd.read_csv("house_price1.csv")

# Features and Target
X = data[['Area', 'Bedrooms', 'Age']].values
Y = data['Price'].values

# Store mean and std for later use
mean = np.mean(X, axis=0)
std = np.std(X, axis=0)

# Feature Scaling
X = (X - mean) / std

m = len(Y)
n = X.shape[1]

# Initialize Weights and Bias
weights = np.zeros(n)
bias = 0

learning_rate = 0.01
iterations = 1000

# Gradient Descent
for i in range(iterations):

    predictions = np.dot(X, weights) + bias

    error = predictions - Y

    dw = (1 / m) * np.dot(X.T, error)
    db = (1 / m) * np.sum(error)

    weights = weights - learning_rate * dw
    bias = bias - learning_rate * db

# Display Parameters
print("Weights:", weights)
print("Bias:", bias)

# Predictions on Training Data
predictions = np.dot(X, weights) + bias

# Plot Actual vs Predicted Prices
plt.figure(figsize=(8, 5))

plt.plot(Y, label="Actual Price")
plt.plot(predictions, label="Predicted Price")

plt.xlabel("House Number")
plt.ylabel("Price")
plt.title("Multiple Linear Regression using Gradient Descent")
plt.legend()

plt.show()

# Predict Price for New House
new_house = np.array([[2400, 5, 3]])

# Apply same normalization
new_house = (new_house - mean) / std

predicted_price = np.dot(new_house, weights) + bias

print("Predicted House Price:", predicted_price[0])