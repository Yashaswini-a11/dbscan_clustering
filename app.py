import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering

from scipy.cluster.hierarchy import dendrogram
from scipy.cluster.hierarchy import linkage

st.set_page_config(
    page_title="Hierarchical Clustering",
    layout="wide"
)

with open("style.css") as f:
    st.markdown(
        f"<style>{f.read()}</style>",
        unsafe_allow_html=True
    )

df = pd.read_csv(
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

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

model = AgglomerativeClustering(
    n_clusters=3
)

clusters = model.fit_predict(
    X_scaled
)

if page == "Dashboard":

    st.title(
        "Hierarchical Clustering Dashboard"
    )

    col1,col2,col3 = st.columns(3)

    col1.metric(
        "Rows",
        df.shape[0]
    )

    col2.metric(
        "Columns",
        df.shape[1]
    )

    col3.metric(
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
        ax=ax
    )

    st.pyplot(fig)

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

    scatter = ax.scatter(
        X_scaled[:,0],
        X_scaled[:,1],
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
    )