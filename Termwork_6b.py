import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter

# Euclidean Distance Function
def euclidean_distance(x1, x2):
    return np.sqrt(np.sum((x1 - x2) ** 2))

# KNN Class
class KNN:

    def __init__(self, k=3):
        self.k = k

    def fit(self, X, y):
        self.X_train = X
        self.y_train = y

    def predict(self, X):
        predictions = [self._predict(x) for x in X]
        return predictions

    def _predict(self, x):

        distances = [
            euclidean_distance(x, x_train)
            for x_train in self.X_train
        ]

        k_indices = np.argsort(distances)[:self.k]

        k_nearest_labels = [
            self.y_train[i]
            for i in k_indices
        ]

        most_common = Counter(k_nearest_labels).most_common(1)

        return most_common[0][0]

# Load Iris Dataset
data = pd.read_csv("iris.csv")

# Features and Target
X = data.iloc[:, :-1].values
Y = data.iloc[:, -1].values

# --------------------------
# Graph Visualization
# --------------------------

classes = np.unique(Y)

for cls in classes:

    indices = np.where(Y == cls)

    plt.scatter(
        X[indices, 0],
        X[indices, 1],
        label=cls
    )

plt.xlabel("Sepal Length")
plt.ylabel("Sepal Width")
plt.title("IRIS Dataset Visualization")
plt.legend()

# --------------------------
# Train-Test Split
# --------------------------

X_train = X[:120]
Y_train = Y[:120]

X_test = X[120:]
Y_test = Y[120:]

# Train Model
model = KNN(k=3)
model.fit(X_train, Y_train)

# Test Predictions
predictions = model.predict(X_test)

print("Actual\t\tPredicted")

for actual, predicted in zip(Y_test, predictions):
    print(actual, "\t", predicted)

# New Flower Prediction
new_flower = np.array([[5.1, 3.5, 1.4, 0.2]])

prediction = model.predict(new_flower)

print("\nPredicted Species for New Flower:")
print(prediction[0])

# Show Graph (keep at the end)
plt.show()