import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load Iris Dataset
data = pd.read_csv("iris.csv")

# Use only feature columns
X = data.iloc[:, :-1].values

# Number of Clusters
k = 3

# Initialize Centroids
centroids = X[:k]

# K-Means Algorithm
for _ in range(10):

    clusters = [[] for _ in range(k)]

    for point in X:

        distances = [
            np.linalg.norm(point - centroid)
            for centroid in centroids
        ]

        cluster_index = np.argmin(distances)

        clusters[cluster_index].append(point)

    new_centroids = []

    for cluster in clusters:
        new_centroids.append(
            np.mean(cluster, axis=0)
        )

    centroids = np.array(new_centroids)

# Print Centroids
print("Final Centroids:")
print(centroids)

# ---------------------------
# Graph Visualization
# ---------------------------

colors = ['red', 'blue', 'green']

for i, cluster in enumerate(clusters):

    cluster = np.array(cluster)

    plt.scatter(
        cluster[:, 0],
        cluster[:, 1],
        color=colors[i],
        label=f'Cluster {i+1}'
    )

# Plot Centroids
plt.scatter(
    centroids[:, 0],
    centroids[:, 1],
    marker='X',
    s=200,
    color='black',
    label='Centroids'
)

plt.xlabel("Sepal Length")
plt.ylabel("Sepal Width")
plt.title("K-Means Clustering on Iris Dataset")
plt.legend()

plt.show()