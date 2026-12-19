import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

st.set_page_config(
    page_title="Mall Customer Segmentation",
    page_icon="🛍️",
    layout="wide"
)
@st.cache_data
def create_demo_data(n=500, seed=42):
    rng = np.random.default_rng(seed)
    profiles = [
        (150, 25, 25, 30, 25),   # cautious / low spend
        (110, 42, 75, 80, 75),   # high income, high spend
        (100, 32, 85, 25, 35),   # high income, low spend
        (80, 24, 30, 75, 80),    # low income, high spend
        (60, 55, 45, 50, 45),    # older / moderate
    ]
    rows = []
    for count, age, income, score, spread in profiles:
        for _ in range(count):
            rows.append({
                "CustomerID": len(rows) + 1,
                "Gender": rng.choice(["Male", "Female"]),
                "Age": int(np.clip(rng.normal(age, 7), 18, 70)),
                "Annual Income (k$)": round(float(np.clip(rng.normal(income, 12), 15, 140)), 1),
                "Spending Score (1-100)": int(np.clip(rng.normal(score, 10), 1, 100))
            })
    df = pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)
    df["CustomerID"] = np.arange(1, len(df) + 1)
    return df

def validate_data(df):
    required = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        st.error("Missing required column(s): " + ", ".join(missing))
        st.stop()
    data = df[required].apply(pd.to_numeric, errors="coerce").dropna()
    if len(data) < 5:
        st.error("Please provide at least five valid customer records.")
        st.stop()
    return data

st.title("🛍️ Mall Customer Segmentation")
st.write("DIVIDE CUSTOMERS INTO GROUPS BASED ON AGE, INCOME AND SPENDING SCORE")


with st.sidebar:
    st.header("Control panel")
    uploaded = st.file_uploader("Upload customer CSV (optional)", type=["csv"])
    st.info("CSV must contain: Age, Annual Income (k$), Spending Score (1-100).")
    k = st.slider("Number of customer segments (K)", 2, 8, 5)
    show_data = st.checkbox("Show dataset preview", value=True)

if uploaded:
    raw_df = pd.read_csv(uploaded)
    st.success("Your CSV file was uploaded.")
else:
    raw_df = create_demo_data()
    st.info("Demo dataset loaded. Upload your own CSV to analyse real customer data.")

features = validate_data(raw_df)
scaler = StandardScaler()
scaled = scaler.fit_transform(features)

model = KMeans(n_clusters=k, random_state=42, n_init=10)
labels = model.fit_predict(scaled)

df = raw_df.loc[features.index].copy()
df["Segment"] = labels + 1

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total customers", f"{len(df):,}")
c2.metric("Number of segments", str(k))
c3.metric("Average annual income", f"${features['Annual Income (k$)'].mean():.1f}k")
c4.metric("Average spending score", f"{features['Spending Score (1-100)'].mean():.1f}")

tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Customer Segments", "Find a Customer Segment", "About Project"])

with tab1:
    st.subheader("Dataset overview")
    if show_data:
        st.dataframe(df.head(20), use_container_width=True)
    st.subheader("Feature distributions")
    col_a, col_b = st.columns(2)
    with col_a:
        fig, ax = plt.subplots()
        ax.hist(features["Age"], bins=18)
        ax.set_xlabel("Age")
        ax.set_ylabel("Number of customers")
        ax.set_title("Customer age distribution")
        st.pyplot(fig)
        plt.close(fig)
    with col_b:
        fig, ax = plt.subplots()
        ax.hist(features["Annual Income (k$)"], bins=18)
        ax.set_xlabel("Annual income (thousand dollars)")
        ax.set_ylabel("Number of customers")
        ax.set_title("Annual income distribution")
        st.pyplot(fig)
        plt.close(fig)
    st.write("**Data quality summary**")
    st.dataframe(raw_df.isna().sum().rename("Missing values").to_frame())

with tab2:
    st.subheader("Visualisation of customer segments")
    pca = PCA(n_components=2, random_state=42)
    points = pca.fit_transform(scaled)
    fig, ax = plt.subplots()
    scatter = ax.scatter(points[:, 0], points[:, 1], c=labels, cmap="viridis", alpha=0.75)
    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")
    ax.set_title("Customer groups (PCA projection)")
    fig.colorbar(scatter, ax=ax, label="Cluster")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Segment profile")
    summary = df.groupby("Segment").agg(
        Customers=("Segment", "size"),
        Average_Age=("Age", "mean"),
        Average_Income=("Annual Income (k$)", "mean"),
        Average_Spending=("Spending Score (1-100)", "mean")
    ).round(1)
    st.dataframe(summary, use_container_width=True)
    st.bar_chart(summary[["Customers"]])

    score = silhouette_score(scaled, labels)
    st.metric("Silhouette score", f"{score:.3f}", help="Closer to 1 generally indicates better-separated clusters; interpret alongside the plot and business context.")

with tab3:
    st.subheader("Estimate the segment for a customer")
    col1, col2, col3 = st.columns(3)
    age = col1.number_input("Age", min_value=18, max_value=100, value=30)
    income = col2.number_input("Annual income ($k)", min_value=1.0, max_value=200.0, value=50.0)
    spending = col3.number_input("Spending score (1-100)", min_value=1, max_value=100, value=50)
    if st.button("Predict customer segment", type="primary"):
        customer = np.array([[age, income, spending]])
        customer_scaled = scaler.transform(customer)
        predicted = int(model.predict(customer_scaled)[0]) + 1
        st.success(f"This customer belongs to Segment {predicted}.")
        st.write("This is a cluster assignment based on similarity to the customers in the selected dataset.")

with tab4:
    st.subheader("Project information")
    st.markdown("""
**Problem:** Mall managers often treat all customers in the same way, even though customers have different income levels and spending patterns.

**AI solution:** K-Means is an unsupervised machine-learning algorithm. It groups customers by similarity without requiring pre-labelled segment names.

**Input features:** Age, annual income and spending score.

**Workflow:** Load data → clean missing/non-numeric values → standardise features → train K-Means → evaluate clusters → interpret customer profiles.

**Business use:** Targeted promotions, loyalty programmes, product recommendations and more effective marketing campaigns.

**Limitations:** Results depend on the selected features, data quality and value of K. Cluster numbers do not have a fixed business meaning; interpret each group using its averages.
""")
    st.download_button("Download segmented customer data", df.to_csv(index=False).encode("utf-8"), "segmented_customers.csv", "text/csv")

st.divider()
st.caption("AI SEMESTER PROJECT | MALL CUSTOMER SEGMENTATION | EDUCATIONAL PURPOSES ")
