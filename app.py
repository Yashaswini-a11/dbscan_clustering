import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN

st.set_page_config(
    page_title="DBSCAN Clustering",
    page_icon="🎯",
    layout="wide"
)

with open("style.css") as f:
    st.markdown(
        f"<style>{f.read()}</style>",
        unsafe_allow_html=True
    )

df = pd.read_csv(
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

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

dbscan = DBSCAN(
    eps=2,
    min_samples=5
)

clusters = dbscan.fit_predict(
    X_scaled
)

if page == "Dashboard":

    st.title(
        "DBSCAN Customer Segmentation"
    )

    col1,col2,col3 = st.columns(3)

    col1.metric(
        "Records",
        df.shape[0]
    )

    col2.metric(
        "Features",
        df.shape[1]
    )

    col3.metric(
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
        ax=ax
    )

    st.pyplot(fig)

elif page == "DBSCAN Analysis":

    st.title(
        "Cluster Visualization"
    )

    fig, ax = plt.subplots(
        figsize=(10,6)
    )

    scatter = ax.scatter(
        X_scaled[:,0],
        X_scaled[:,1],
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
    )