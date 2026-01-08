import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import linkage

# ------------------ Load Dataset ------------------
df = pd.read_csv("OnlineRetail.csv", encoding="latin1")

# ------------------ Cleaning ------------------
df = df.dropna(subset=["CustomerID"])
df = df[df["Quantity"] > 0]
df = df[df["UnitPrice"] > 0]

# ------------------ Customer-Level Aggregation ------------------
customer_df = df.groupby("CustomerID").agg({
    "Quantity": "sum",
    "UnitPrice": "mean"
})

# ------------------ Scaling ------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(customer_df)

# ------------------ Sampling (IMPORTANT) ------------------
X_sample = X_scaled[:1000]   # never exceed 2000

# ------------------ Hierarchical Clustering ------------------
Z = linkage(X_sample, method="ward")

# ------------------ Save Pickle ------------------
model = {
    "scaler": scaler,
    "linkage_matrix": Z
}

with open("hierarchical_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Pickle file saved as hierarchical_model.pkl")
