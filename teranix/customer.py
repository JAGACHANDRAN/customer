import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# ==========================================
# STEP 1: GENERATE SYNTHETIC DATA
# ==========================================
print("Step 1: Generating synthetic customer dataset...")
np.random.seed(42)
n_customers = 1000

data = {
    'CustomerID': range(1001, 1001 + n_customers),
    'Age': np.random.randint(18, 70, size=n_customers),
    'AnnualIncome_k': np.random.randint(20, 120, size=n_customers),
    'SpendingScore_1_100': np.random.randint(1, 100, size=n_customers),
    'Recency_Days': np.random.randint(1, 365, size=n_customers),
    'Frequency_Visits_Year': np.random.randint(1, 50, size=n_customers),
    'MonetaryValue_USD': np.random.randint(50, 5000, size=n_customers)
}

df = pd.DataFrame(data)
df.to_csv('customer_data.csv', index=False)
print("-> Saved raw data to 'customer_data.csv'\n")

# ==========================================
# STEP 2: PREPROCESSING & FEATURE SCALING
# ==========================================
print("Step 2: Preprocessing and scaling features...")
features = ['Age', 'AnnualIncome_k', 'SpendingScore_1_100', 'Recency_Days', 'Frequency_Visits_Year', 'MonetaryValue_USD']
X = df[features]

# Scale features so variables with large ranges (like MonetaryValue) don't dominate the distance calculation
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("-> Features scaled successfully.\n")

# ==========================================
# STEP 3: ELBOW METHOD TO FIND OPTIMAL K
# ==========================================
print("Step 3: Calculating Within-Cluster Sum of Squares (WCSS) for Elbow Curve...")
wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

print("-> Close the plot window to proceed with clustering execution.")
plt.figure(figsize=(8, 4))
plt.plot(range(1, 11), wcss, marker='o', linestyle='--', color='b')
plt.title('Elbow Method for Optimal Number of Clusters')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('WCSS (Inertia)')
plt.grid(True)
plt.show()

# ==========================================
# STEP 4: TRAIN FINAL K-MEANS MODEL
# ==========================================
# Adjust optimal_clusters based on your elbow analysis if needed (defaulting to 4 here)
optimal_clusters = 4
print(f"\nStep 4: Training final K-Means model with K={optimal_clusters}...")

kmeans = KMeans(n_clusters=optimal_clusters, init='k-means++', random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X_scaled)

# Evaluate performance
score = silhouette_score(X_scaled, df['Cluster'])
print(f"-> Silhouette Score for {optimal_clusters} clusters: {score:.2f}\n")

# ==========================================
# STEP 5: PROFILING & EXPORTING SEGMENTS
# ==========================================
print("Step 5: Generating cluster profiles and exporting segmented data...")

# Calculate means for each cluster to understand customer persona behaviors
cluster_profile = df.groupby('Cluster')[features].mean().round(2)
cluster_sizes = df['Cluster'].value_counts().to_frame().rename(columns={'count': 'CustomerCount'})
final_profile = cluster_sizes.join(cluster_profile)

print("\n==============================================")
print("          FINAL CLUSTER PROFILES              ")
print("==============================================")
print(final_profile)
print("==============================================\n")

# Export final segmented list for targeting or Power BI loading
df.to_csv('segmented_customers.csv', index=False)
print("-> Complete segmented dataset saved to 'segmented_customers.csv'")
print("Project Execution Finished Successfully!")