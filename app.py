import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression
import numpy as np

st.title("Sales Forecasting")

file = st.file_uploader("Upload CSV", type="csv")

if file:
    df = pd.read_csv(file)
    st.dataframe(df.head())

    if "sales" in df.columns:
        df["index"] = np.arange(len(df))
        X = df[["index"]]
        y = df["sales"]

        model = LinearRegression()
        model.fit(X, y)

        future = np.array([[len(df)]])
        pred = model.predict(future)

        st.write(f"Next predicted sales: {pred[0]}")
