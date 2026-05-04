import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans


print("Loading dataset...")
dataset = pd.read_csv('Mall_Customers.csv')


X = dataset.iloc[:, [3, 4]].values


print("Calculating the Elbow Method to find optimal 'k'...")
wcss = [] 
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(range(1, 11), wcss, marker='o', linestyle='--')
plt.title('The Elbow Method')
plt.xlabel('Number of clusters (k)')
plt.ylabel('WCSS')
plt.grid(True)
plt.savefig('elbow_method.png')
print("Saved Elbow Method graph as 'elbow_method.png'. The elbow usually forms at k=5.")

# 4. Train the K-Means model on the dataset
# Based on the elbow method, 5 is generally the optimal number of clusters for this dataset.
k = 5
print(f"Training K-Means model with {k} clusters...")
kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42)

# fit_predict returns the cluster number for each data point
y_kmeans = kmeans.fit_predict(X)

# Add the cluster labels to our original dataset for reference
dataset['Cluster'] = y_kmeans

# 5. Visualize the Clusters
print("Visualizing the clusters...")
plt.figure(figsize=(10, 7))

# Plot each cluster using a different color
colors = ['red', 'blue', 'green', 'cyan', 'magenta']
for i in range(k):
    plt.scatter(X[y_kmeans == i, 0], X[y_kmeans == i, 1], s=100, c=colors[i], label=f'Cluster {i+1}')

# Plot the centroids (the center of each cluster)
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], s=300, c='yellow', label='Centroids', marker='*')

plt.title('Clusters of Retail Customers')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.legend()
plt.grid(True)

# Save the final plot
plt.savefig('customer_clusters.png')
print("Saved customer clusters graph as 'customer_clusters.png'.")
print("Done! Check the generated image files.")
