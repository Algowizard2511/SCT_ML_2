# Retail Customer Segmentation using K-Means Clustering

## Overview
This project is part of a machine learning internship task. It implements a **Customer Segmentation** model using the **K-Means Clustering** algorithm to group retail store customers based on their purchase history.

By understanding these segments, a retail business can tailor its marketing strategies, optimize ad spending, and provide personalized services to different types of customers.

## Technologies Used
- **Python 3**
- **Pandas** (Data manipulation)
- **Scikit-Learn** (Machine Learning model)
- **Matplotlib / Seaborn** (Data visualization)

## Dataset
The project uses the `Mall_Customers.csv` dataset, which contains the following key columns:
- `CustomerID`: Unique ID assigned to the customer
- `Gender`: Gender of the customer
- `Age`: Age of the customer
- `Annual Income (k$)`: Annual income of the customer in thousands of dollars
- `Spending Score (1-100)`: Score assigned by the mall based on customer behavior and purchasing nature

*Note: For the purpose of 2D visualization and simplicity, this model specifically focuses on grouping customers by **Annual Income** and **Spending Score**.*

## Methodology
1. **Data Loading:** Extracted the relevant features (Income and Spending Score).
2. **The Elbow Method:** Plotted the Within-Cluster Sum of Squares (WCSS) to determine the optimal number of clusters (`k`). The "elbow" of the graph indicated that 5 is the optimal number of clusters.
3. **Model Training:** Trained the K-Means clustering algorithm with `k=5`.
4. **Visualization:** Plotted the final segments and their centroids to easily identify the different customer profiles.

## Customer Segments Identified
The K-Means algorithm successfully divided the customers into 5 distinct groups:
1. **Careful:** High Income, Low Spenders
2. **Standard:** Average Income, Average Spenders
3. **Target:** High Income, High Spenders (The store's best customers)
4. **Careless:** Low Income, High Spenders
5. **Sensible:** Low Income, Low Spenders

## How to Run the Project
You can explore this project by running either the Python script or the Jupyter Notebook.

### Option 1: Jupyter Notebook (Recommended)
1. Open `kmeans_clustering.ipynb` in your preferred IDE (e.g., VS Code, JupyterLab).
2. Run the cells sequentially to see the step-by-step process and inline graphs.

### Option 2: Python Script
1. Open your terminal or command prompt.
2. Navigate to the project directory.
3. Run the script:
   ```bash
   python kmeans_clustering.py
   ```
4. The script will generate and save two images:
   - `elbow_method.png`: Shows the elbow method graph used to find `k`.
   - `customer_clusters.png`: Shows the final customer segmentation plot.
