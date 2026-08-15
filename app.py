
import streamlit as st
import numpy as np
import joblib


# Load saved model
model = joblib.load(
    "kmeans_model.pkl"
)

# Load scaler
scaler = joblib.load(
    "cluster_scaler.pkl"
)

# Load column names
columns = joblib.load(
    "cluster_columns.pkl"
)


# Page configuration
st.set_page_config(
    page_title="K-Means Iris Clustering",
    layout="centered"
)


# Title
st.title("🌸 K-Means Iris Clustering")

st.write(
    "Enter Iris flower measurements "
    "to predict its cluster."
)


# Input fields

sepal_length = st.number_input(
    "Sepal Length (cm)",
    min_value=0.0,
    max_value=10.0,
    value=5.1,
    step=0.1
)

sepal_width = st.number_input(
    "Sepal Width (cm)",
    min_value=0.0,
    max_value=10.0,
    value=3.5,
    step=0.1
)

petal_length = st.number_input(
    "Petal Length (cm)",
    min_value=0.0,
    max_value=10.0,
    value=1.4,
    step=0.1
)

petal_width = st.number_input(
    "Petal Width (cm)",
    min_value=0.0,
    max_value=10.0,
    value=0.2,
    step=0.1
)


# Prediction button

if st.button("Predict Cluster"):

    input_data = np.array([
        [
            sepal_length,
            sepal_width,
            petal_length,
            petal_width
        ]
    ])


    # Scale input
    input_scaled = scaler.transform(
        input_data
    )


    # Predict cluster
    cluster = model.predict(
        input_scaled
    )[0]


    st.success(
        f"Predicted Cluster: {cluster}"
    )

    st.info(
        "K-Means cluster numbers are labels "
        "and do not directly represent flower species."
    )
