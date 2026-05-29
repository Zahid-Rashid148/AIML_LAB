import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Read CSV file
data = pd.read_csv("house_price.csv")

# Independent variable (Area)
x = data["Area"].values

# Dependent variable (Price)
y = data["Price"].values

# Calculate mean
mean_x = np.mean(x)
mean_y = np.mean(y)

# Least Squares Method
numerator = np.sum((x - mean_x) * (y - mean_y))
denominator = np.sum((x - mean_x) ** 2)

b1 = numerator / denominator
b0 = mean_y - b1 * mean_x

print("Slope (b1):", b1)
print("Intercept (b0):", b0)

# Prediction
x_test = float(input("Enter House Area: "))
prediction = b0 + b1 * x_test

print("Predicted House Price:", prediction)

# Regression Line
y_pred = b0 + b1 * x

# Plot Graph
plt.scatter(x, y, label="Actual Data")
plt.plot(x, y_pred, label="Regression Line")

plt.xlabel("Area")
plt.ylabel("Price")
plt.title("House Price Prediction using Linear Regression")
plt.legend()

plt.show()