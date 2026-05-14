"""
Streamlit app: advertising budgets → predicted sales (polynomial regression, degree 2).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures

DATA_PATH = Path(__file__).resolve().parent / "advertising.csv"


@st.cache_data
def load_and_train(csv_path: str):
    df = pd.read_csv(csv_path)
    X = df[["TV", "Radio", "Newspaper"]]
    y = df["Sales"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    poly = PolynomialFeatures(degree=2, include_bias=False)
    X_train_poly = poly.fit_transform(X_train)
    X_test_poly = poly.transform(X_test)
    model = LinearRegression()
    model.fit(X_train_poly, y_train)
    y_pred = model.predict(X_test_poly)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    return df, poly, model, X_test, y_test, y_pred, mse, r2


def main():
    st.set_page_config(
        page_title="Advertising Sales Predictor",
        page_icon="📊",
        layout="wide",
    )
    st.title("Advertising → Sales prediction")
    st.markdown(
        "Polynomial regression (degree 2) on the classic advertising dataset. "
        "Enter your **TV**, **Radio**, and **Newspaper** budgets below to predict **Sales**."
    )

    if not DATA_PATH.is_file():
        st.error(f"Missing dataset: `{DATA_PATH}`. Place `advertising.csv` next to `app.py`.")
        st.stop()

    df, poly, model, _X_test, y_test, y_pred, mse, r2 = load_and_train(str(DATA_PATH))

    col_metrics, col_predict = st.columns((1, 2), gap="large")

    with col_metrics:
        st.subheader("Model on held-out test set")
        st.metric("R² score", f"{r2:.4f}")
        st.metric("Mean squared error", f"{mse:.2f}")

    with col_predict:
        st.subheader("Your advertising budgets")
        st.caption("Type each budget in its field; the prediction updates when values change.")

        c1, c2, c3 = st.columns(3)
        with c1:
            tv = st.number_input(
                "TV budget",
                min_value=0.0,
                max_value=500.0,
                value=200.0,
                step=1.0,
                help="TV advertising spend (same units as the CSV).",
            )
        with c2:
            radio = st.number_input(
                "Radio budget",
                min_value=0.0,
                max_value=100.0,
                value=40.0,
                step=0.5,
                help="Radio advertising spend.",
            )
        with c3:
            newspaper = st.number_input(
                "Newspaper budget",
                min_value=0.0,
                max_value=150.0,
                value=30.0,
                step=0.5,
                help="Newspaper advertising spend.",
            )

        user_df = pd.DataFrame({"TV": [tv], "Radio": [radio], "Newspaper": [newspaper]})
        user_poly = poly.transform(user_df)
        predicted = float(model.predict(user_poly)[0])

        st.markdown("---")
        st.metric("Predicted sales", f"{predicted:.2f}")

    st.subheader("Dataset preview")
    st.dataframe(df.head(10), use_container_width=True)

    tab1, tab2 = st.tabs(["Actual vs predicted (test)", "TV spend vs sales (curve)"])

    with tab1:
        fig1, ax1 = plt.subplots(figsize=(8, 5))
        ax1.scatter(y_test, y_pred, alpha=0.7, edgecolors="k", linewidths=0.3)
        lims = [
            min(y_test.min(), y_pred.min()),
            max(y_test.max(), y_pred.max()),
        ]
        ax1.plot(lims, lims, "r--", lw=1, label="Perfect fit")
        ax1.set_xlabel("Actual sales")
        ax1.set_ylabel("Predicted sales")
        ax1.set_title("Test set: actual vs predicted sales")
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        st.pyplot(fig1)
        plt.close(fig1)

    with tab2:
        tv_range = np.linspace(df["TV"].min(), df["TV"].max(), 100)
        avg_radio = df["Radio"].mean()
        avg_newspaper = df["Newspaper"].mean()
        plot_df = pd.DataFrame(
            {
                "TV": tv_range,
                "Radio": [avg_radio] * len(tv_range),
                "Newspaper": [avg_newspaper] * len(tv_range),
            }
        )
        curve = model.predict(poly.transform(plot_df))

        fig2, ax2 = plt.subplots(figsize=(10, 5))
        ax2.plot(tv_range, curve, label="Predicted sales")
        ax2.axvline(tv, color="orange", linestyle="--", linewidth=1, label="Your TV budget")
        ax2.set_xlabel("TV advertising budget")
        ax2.set_ylabel("Predicted sales")
        ax2.set_title(
            f"Sales vs TV (Radio & Newspaper fixed at dataset means: {avg_radio:.1f}, {avg_newspaper:.1f})"
        )
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        st.pyplot(fig2)
        plt.close(fig2)


if __name__ == "__main__":
    main()
