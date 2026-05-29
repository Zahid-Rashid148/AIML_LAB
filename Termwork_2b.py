import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Read CSV file
data = pd.read_csv("house_price.csv")

# Independent variable (Area)
x = data["Area"].values.astype(float)

# Dependent variable (Price)
y = data["Price"].values.astype(float)

# Initialize parameters
m = 0
c = 0

learning_rate = 0.0000001
iterations = 1000

n = len(x)

# Gradient Descent
for _ in range(iterations):

    y_pred = m * x + c

    dm = (-2 / n) * np.sum(x * (y - y_pred))
    dc = (-2 / n) * np.sum(y - y_pred)

    m = m - learning_rate * dm
    c = c - learning_rate * dc

print("Slope (m):", m)
print("Intercept (c):", c)

# Prediction
area = float(input("Enter House Area: "))
prediction = m * area + c

print("Predicted House Price:", prediction)

# Plot Graph
y_line = m * x + c

plt.scatter(x, y, label="Actual Data")
plt.plot(x, y_line, label="Regression Line")

plt.xlabel("Area")
plt.ylabel("Price")
plt.title("Linear Regression using Gradient Descent")
plt.legend()

plt.show()