import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
<<<<<<< HEAD
from sklearn.cluster import DBSCAN

st.set_page_config(
    page_title="DBSCAN Clustering",
=======
from sklearn.cluster import AgglomerativeClustering

from scipy.cluster.hierarchy import dendrogram
from scipy.cluster.hierarchy import linkage

st.set_page_config(
    page_title="Hierarchical Clustering",
>>>>>>> 95e96a4bada42f37f24571c2212797d798248fea
    layout="wide"
)

with open("style.css") as f:
    st.markdown(
        f"<style>{f.read()}</style>",
        unsafe_allow_html=True
    )

df = pd.read_csv(
<<<<<<< HEAD
    "CC GENERAL.csv"
)

df.fillna(
    df.mean(numeric_only=True),
    inplace=True
)

df.drop(
    "CUST_ID",
    axis=1,
    inplace=True
)

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "Dashboard",
        "EDA",
        "DBSCAN Analysis",
        "Outlier Detection"
    ]
)

X = df.copy()
=======
    "Wholesale customers data.csv"
)

st.sidebar.title(
    "Navigation"
)

page = st.sidebar.radio(
    "Select",
    [
        "Dashboard",
        "EDA",
        "Dendrogram",
        "Cluster Analysis"
    ]
)

X = df.drop(
    ["Channel","Region"],
    axis=1
)
>>>>>>> 95e96a4bada42f37f24571c2212797d798248fea

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

<<<<<<< HEAD
dbscan = DBSCAN(
    eps=2,
    min_samples=5
)

clusters = dbscan.fit_predict(
=======
model = AgglomerativeClustering(
    n_clusters=3
)

clusters = model.fit_predict(
>>>>>>> 95e96a4bada42f37f24571c2212797d798248fea
    X_scaled
)

if page == "Dashboard":

    st.title(
<<<<<<< HEAD
        "DBSCAN Customer Segmentation"
=======
        "Hierarchical Clustering Dashboard"
>>>>>>> 95e96a4bada42f37f24571c2212797d798248fea
    )

    col1,col2,col3 = st.columns(3)

    col1.metric(
<<<<<<< HEAD
        "Records",
=======
        "Rows",
>>>>>>> 95e96a4bada42f37f24571c2212797d798248fea
        df.shape[0]
    )

    col2.metric(
<<<<<<< HEAD
        "Features",
=======
        "Columns",
>>>>>>> 95e96a4bada42f37f24571c2212797d798248fea
        df.shape[1]
    )

    col3.metric(
<<<<<<< HEAD
        "Noise Points",
        list(clusters).count(-1)
    )

    st.dataframe(
        df.head()
    )

elif page == "EDA":

    st.title("Exploratory Data Analysis")

    fig, ax = plt.subplots(
        figsize=(10,6)
    )

    sns.heatmap(
        df.corr(),
        annot=False,
        cmap="coolwarm",
=======
        "Clusters",
        3
    )

    st.dataframe(df.head())

elif page == "EDA":

    st.title("EDA")

    fig,ax = plt.subplots()

    sns.heatmap(
        df.corr(numeric_only=True),
        annot=True,
>>>>>>> 95e96a4bada42f37f24571c2212797d798248fea
        ax=ax
    )

    st.pyplot(fig)

<<<<<<< HEAD
elif page == "DBSCAN Analysis":

    st.title(
        "Cluster Visualization"
    )

    fig, ax = plt.subplots(
        figsize=(10,6)
    )
=======
elif page == "Dendrogram":

    st.title("Dendrogram")

    Z = linkage(
        X_scaled,
        method="ward"
    )

    fig,ax = plt.subplots(
        figsize=(12,5)
    )

    dendrogram(
        Z,
        ax=ax
    )

    st.pyplot(fig)

elif page == "Cluster Analysis":

    st.title(
        "Cluster Analysis"
    )

    fig,ax = plt.subplots()
>>>>>>> 95e96a4bada42f37f24571c2212797d798248fea

    scatter = ax.scatter(
        X_scaled[:,0],
        X_scaled[:,1],
<<<<<<< HEAD
        c=clusters,
        cmap="viridis"
    )

    legend = ax.legend(
        *scatter.legend_elements(),
        title="Cluster"
    )

    ax.add_artist(legend)

    st.pyplot(fig)

elif page == "Outlier Detection":

    st.title(
        "Noise Point Analysis"
    )

    noise_count = list(
        clusters
    ).count(-1)

    st.metric(
        "Total Noise Points",
        noise_count
    )

    outliers = df[
        clusters == -1
    ]

    st.dataframe(
        outliers.head(20)
=======
        c=clusters
    )

    st.pyplot(fig)

    cluster_df = pd.DataFrame(
        {
            "Cluster":clusters
        }
    )

    st.dataframe(
        cluster_df["Cluster"].value_counts()
>>>>>>> 95e96a4bada42f37f24571c2212797d798248fea
    )