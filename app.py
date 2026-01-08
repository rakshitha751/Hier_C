import streamlit as st
import pickle
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram

# ------------------ Page Title ------------------
st.set_page_config(page_title="Hierarchical Clustering", layout="wide")
st.title("🧠 Hierarchical Clustering (Pickle Based)")

# ------------------ Load Pickle ------------------
@st.cache_data
def load_model():
    with open("hierarchical_model.pkl", "rb") as f:
        model = pickle.load(f)
    return model

model = load_model()
Z = model["linkage_matrix"]

st.success("✅ Pickle file loaded successfully")

# ------------------ Dendrogram ------------------
st.subheader("📊 Customer Dendrogram")

fig, ax = plt.subplots(figsize=(12, 6))
dendrogram(
    Z,
    truncate_mode="lastp",
    p=30,
    leaf_rotation=90
)

plt.xlabel("Cluster Size")
plt.ylabel("Distance")

st.pyplot(fig)
