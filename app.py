"""streamlit app"""

import pickle

import numpy as np
import streamlit as st

CLASS_NAMES = {0: "Setosa", 1: "Versicolor", 2: "Virginica"}


@st.cache_resource
def load_artifacts():
    """load the trained model and fitted scaler once"""
    with open("models/svc_best_model.pkl", "rb") as file:
        model = pickle.load(file)
    with open("models/standardscaler.pkl", "rb") as file:
        scaler = pickle.load(file)
    return model, scaler


def web_app():
    """web app method"""
    st.title("Iris Species Predictor")

    sepal_length = st.number_input("Sepal Length (cm)", min_value=0.0, value=5.8, step=0.1)
    sepal_width = st.number_input("Sepal Width (cm)", min_value=0.0, value=3.0, step=0.1)
    petal_length = st.number_input("Petal Length (cm)", min_value=0.0, value=4.3, step=0.1)
    petal_width = st.number_input("Petal Width (cm)", min_value=0.0, value=1.3, step=0.1)

    model, scaler = load_artifacts()

    if st.button("Predict"):
        features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
        pred = model.predict(scaler.transform(features))[0]
        st.success(f"Predicted species: {CLASS_NAMES.get(pred, pred)}")


if __name__ == "__main__":
    web_app()
