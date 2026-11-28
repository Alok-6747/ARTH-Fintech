import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import linkage, dendrogram

df = pd.read_csv(
    "data/processed/customers_ml_ready.csv"
)

Path("reports/clustering").mkdir(
    parents=True, exist_ok=True
)

features = [
    "monthly_revenue",
    "profit_margin",
    "credit_score",
    "debt_burden",
    "reserve_coverage",
    "dscr_proxy",
    "business_age",
    "past_late_payments",
    "loan_to_annual_revenue"
]

X = df[features].copy()

X["monthly_revenue"] = np.log1p(
    X["monthly_revenue"]
)

X["dscr_proxy"] = np.log1p(
    X["dscr_proxy"]
)

imputer = SimpleImputer(strategy="median")
scaler = StandardScaler()

X_clean = imputer.fit_transform(X)
X_scaled = scaler.fit_transform(X_clean)

print("Clustering dataset:", X_scaled.shape)

inertias = []
silhouettes = []

k_values = range(2, 11)

for k in k_values:

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(X_scaled)

    inertias.append(model.inertia_)

    score = silhouette_score(
        X_scaled,
        labels,
        sample_size=3000,
        random_state=42
    )

    silhouettes.append(score)

    print(f"K={k}, Silhouette={score:.4f}")

best_k = list(k_values)[np.argmax(silhouettes)]

print("\nOptimal K:", best_k)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(k_values, inertias, marker="o")
axes[0].set_title("Elbow Method")
axes[0].set_xlabel("Number of Clusters")
axes[0].set_ylabel("Inertia")

axes[1].plot(k_values, silhouettes, marker="o")
axes[1].set_title("Silhouette Analysis")
axes[1].set_xlabel("Number of Clusters")
axes[1].axvline(best_k, color="red", linestyle="--")

plt.tight_layout()

plt.savefig(
    "reports/clustering/optimal_clusters.png",
    dpi=300
)

plt.close()

kmeans = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=10
)

df["cluster"] = kmeans.fit_predict(X_scaled)

profile = df.groupby("cluster").agg(
    customers=("customer_id", "count"),
    avg_revenue=("monthly_revenue", "mean"),
    avg_margin=("profit_margin", "mean"),
    avg_credit_score=("credit_score", "mean"),
    avg_dscr=("dscr_proxy", "mean"),
    avg_debt_burden=("debt_burden", "mean"),
    avg_reserve_coverage=("reserve_coverage", "mean"),
    default_rate=("default", "mean")
)

print("\nCUSTOMER SEGMENT PROFILES")
print(profile.round(3).to_string())

profile.to_csv(
    "reports/clustering/customer_profiles.csv"
)

pca = PCA(n_components=2)

components = pca.fit_transform(X_scaled)

df["PC1"] = components[:, 0]
df["PC2"] = components[:, 1]

print("\nExplained Variance Ratio:")
print(pca.explained_variance_ratio_)

print("Total explained variance:",
      pca.explained_variance_ratio_.sum())

loadings = pd.DataFrame(
    pca.components_.T,
    index=features,
    columns=["PC1", "PC2"]
)

print("\nPCA Feature Loadings:")
print(loadings.round(4))

plt.figure(figsize=(12, 8))

sns.scatterplot(
    data=df,
    x="PC1",
    y="PC2",
    hue="cluster",
    palette="tab10",
    alpha=0.5,
    s=20
)

plt.title("Arth - Customer Financial Segmentation")
plt.tight_layout()

plt.savefig(
    "reports/clustering/pca_segments.png",
    dpi=300
)

plt.close()

pca = PCA(n_components=2)

components = pca.fit_transform(X_scaled)

df["PC1"] = components[:, 0]
df["PC2"] = components[:, 1]

print("\nExplained Variance Ratio:")
print(pca.explained_variance_ratio_)

print("Total explained variance:",
      pca.explained_variance_ratio_.sum())

loadings = pd.DataFrame(
    pca.components_.T,
    index=features,
    columns=["PC1", "PC2"]
)

print("\nPCA Feature Loadings:")
print(loadings.round(4))

plt.figure(figsize=(12, 8))

sns.scatterplot(
    data=df,
    x="PC1",
    y="PC2",
    hue="cluster",
    palette="tab10",
    alpha=0.5,
    s=20
)

plt.title("Arth - Customer Financial Segmentation")
plt.tight_layout()

plt.savefig(
    "reports/clustering/pca_segments.png",
    dpi=300
)

plt.close()


fig, axes = plt.subplots(1, 2, figsize=(14, 6))

profile["default_rate"].mul(100).plot(
    kind="bar",
    ax=axes[0],
    color="steelblue"
)

axes[0].set_title("Default Rate by Customer Segment")
axes[0].set_ylabel("Default Rate (%)")

profile["avg_dscr"].plot(
    kind="bar",
    ax=axes[1],
    color="seagreen"
)

axes[1].set_title("Repayment Capacity by Segment")
axes[1].set_ylabel("Average DSCR")

plt.tight_layout()

plt.savefig(
    "reports/clustering/segment_analysis.png",
    dpi=300
)

joblib.dump({
    "features": features,
    "log_features": ["monthly_revenue", "dscr_proxy"],
    "imputer": imputer,
    "scaler": scaler,
    "kmeans": kmeans,
    "pca": pca
}, "models/customer_segmentation.pkl")

df.to_csv(
    "data/processed/customers_segmented.csv",
    index=False
)

loadings.to_csv(
    "reports/clustering/pca_loadings.csv"
)

print("\nCustomer Intelligence Engine completed.")

plt.show()


