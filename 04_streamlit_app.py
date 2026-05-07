# 04_streamlit_app.py
# Medical Inventory Optimization — Streamlit Deployment Dashboard
#
# This is the production deployment script used during the internship.
# The live deployment screenshot is in outputs/deployment_screenshot.png
#
# Usage:
#   streamlit run 04_streamlit_app.py
#
# Author : Dharani Bhumireddy
# Project: Medical Inventory Optimization — 360DigiTMG Internship
# Period : Jul 2023 – Jan 2024

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sqlalchemy import create_engine

# ── load model ─────────────────────────────────────────────────────────────
MODEL_PATH      = os.path.join("outputs", "best_model_sarimax.pkl")
PREPROCESS_PATH = os.path.join("outputs", "preprocess_fit.pkl")


@st.cache_resource
def load_model():
    sarimax_model  = joblib.load(MODEL_PATH)
    preprocess_fit = joblib.load(PREPROCESS_PATH)
    return sarimax_model, preprocess_fit


def main():
    st.set_page_config(page_title="Medical Inventory Forecast", layout="wide")

    # ── header ─────────────────────────────────────────────────────────────
    st.markdown("""
    <div style="background-color:tomato;padding:10px">
    <h2 style="color:white;text-align:center;">Medical Inventory — Demand Forecasting</h2>
    </div>
    """, unsafe_allow_html=True)
    st.text("")

    st.markdown("""
    **SARIMAX(4,1,10)(1,0,1,52)** — Best model among 13 compared.
    Upload your inventory file to generate weekly demand forecasts.
    - MAPE: **5.84%** | RMSE calculated on training data
    """)

    # ── sidebar ─────────────────────────────────────────────────────────────
    st.sidebar.title("Forecasting")

    uploaded_file = st.sidebar.file_uploader(
        "Choose a file",
        type=['csv', 'xlsx'],
        accept_multiple_files=False,
        key="fileUploader"
    )

    st.sidebar.markdown("""
    <div style="background-color:tomato;padding:10px">
    <p style="color:white;text-align:center;">Database Credentials (optional)</p>
    </div>
    """, unsafe_allow_html=True)

    user = st.sidebar.text_input("MySQL User",     "root")
    pw   = st.sidebar.text_input("MySQL Password", type="password")
    db   = st.sidebar.text_input("Database Name",  "inventory_db")

    # ── load data ───────────────────────────────────────────────────────────
    if uploaded_file is None:
        st.sidebar.warning("Upload a CSV or Excel file to start forecasting.")
        st.info("Upload your inventory file in the sidebar to begin.")
        return

    try:
        data = pd.read_csv(uploaded_file)
    except Exception:
        try:
            data = pd.read_excel(uploaded_file)
        except Exception as e:
            st.error(f"Could not read file: {e}")
            return

    st.subheader("Uploaded Data Preview")
    st.dataframe(data.head(10))

    # ── predict ─────────────────────────────────────────────────────────────
    if st.button("Generate Forecast"):
        with st.spinner("Running SARIMAX forecast..."):
            try:
                sarimax_model, preprocess_fit = load_model()

                inventory = data.copy()
                inventory['Patient_ID'] = inventory['Patient_ID'].astype(str)
                inventory['Dateofbill'] = pd.to_datetime(inventory['Dateofbill'])
                inventory.drop_duplicates(inplace=True, keep='first')

                # prepare exogenous features — same pipeline as training
                sarimax_data = inventory.drop(['Patient_ID'], axis=1, errors='ignore')
                for col in ['Typeofsales', 'DrugName', 'RtnMRP', 'Final_Sales',
                            'Dateofbill', 'SubCat', 'Specialisation', 'Quantity']:
                    if col in sarimax_data.columns:
                        sarimax_data.drop(col, axis=1, inplace=True)

                sarimax_preprocessed = pd.DataFrame(
                    preprocess_fit.transform(sarimax_data).toarray(),
                    columns=preprocess_fit.get_feature_names_out()
                )

                inventory['weekofbill'] = (
                    inventory['Dateofbill'].dt.isocalendar().week.astype(int)
                )
                sarimax_data = pd.concat(
                    [sarimax_preprocessed,
                     inventory[['weekofbill', 'Quantity']]], axis=1
                )
                sarimax_data = sarimax_data.groupby('weekofbill').sum().reset_index()

                pred_sarimax = sarimax_model.predict(
                    start=sarimax_data.index[0],
                    end=sarimax_data.index[-1]
                )

                # ── results table ────────────────────────────────────────
                results = pd.concat(
                    [sarimax_data[['weekofbill', 'Quantity']], pred_sarimax],
                    axis=1
                )
                results.columns = ['weekofbill', 'Actual_Quantity',
                                    'Predicted_Quantity']

                st.subheader(":red[Forecast Results]")
                cm     = sns.light_palette("blue", as_cmap=True)
                styled = results.style.background_gradient(cmap=cm).format(precision=2)
                st.table(styled)

                # ── save to database ─────────────────────────────────────
                if pw:
                    try:
                        engine = create_engine(
                            f"mysql+pymysql://{user}:{pw}@localhost/{db}"
                        )
                        results.to_sql('forecast_results_dd', con=engine,
                                       if_exists='replace', index=False,
                                       chunksize=1000)
                        st.success(f"Results saved to {db}.forecast_results_dd")
                    except Exception as e:
                        st.warning(f"Database save failed: {e}")

                # ── forecast chart ───────────────────────────────────────
                st.text("")
                st.subheader(":red[Forecast vs Actual Outcomes]")
                fig, ax = plt.subplots()
                ax.plot(sarimax_data['Quantity'], '-b', label='Actual Value')
                ax.plot(pred_sarimax,             '-r', label='Predicted Value')
                ax.legend()
                st.pyplot(fig)

                # ── download ─────────────────────────────────────────────
                csv = results.to_csv(index=False).encode('utf-8')
                st.download_button(
                    "Download Forecast CSV",
                    data=csv,
                    file_name="forecast_results.csv",
                    mime="text/csv"
                )

            except Exception as e:
                st.error(f"Forecasting error: {e}")
                st.info("Make sure your file has the same columns as the training data.")


if __name__ == '__main__':
    main()
