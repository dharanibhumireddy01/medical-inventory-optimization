# Medical Inventory Optimization — SARIMAX Demand Forecasting

![Tests](https://github.com/dharanibhumireddy01/medical-inventory-optimization/actions/workflows/tests.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![MAPE](https://img.shields.io/badge/MAPE-5.84%25-green)
![Models](https://img.shields.io/badge/models%20compared-13-orange)

---

## Project Background

This project was completed during my **Data Science Internship at 360DigiTMG, Hyderabad (July 2023 – January 2024)**.

The hospital supply chain team was facing two simultaneous problems — drug shortages causing patient care delays, and overstocking tying up procurement budget. Manual demand forecasting based on intuition was the root cause of both problems.

I built an end-to-end forecasting system that predicts weekly medication demand, deployed as a live Streamlit web dashboard connected to MySQL.

![Deployment Screenshot](outputs/deployment_screenshot.png)

---

## Problem Statement

Hospital pharmacy inventory faces a dual challenge:

**Understocking** — critical medications run out, patients cannot be treated, emergency procurement costs 2–3× the standard price.

**Overstocking** — budget is locked in slow-moving stock, drugs expire before use, storage space is wasted.

Both problems come from inaccurate weekly demand forecasting. The goal: build a model with MAPE below 10% — accurate enough to replace manual ordering decisions.

**Result: SARIMAX achieved MAPE = 5.84%** — best among 13 models compared.

---

## How to Run

### Step 1 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Run preprocessing
```bash
python 01_data_preprocessing.py
```
Updates `DATA_PATH` in the script to point to your inventory Excel file first.

### Step 3 — Run EDA
```bash
python 02_eda.py
```
Generates 13 charts to `outputs/figures/` and a Sweetviz HTML report.

### Step 4 — Build and compare all 13 models
```bash
python 03_model_building.py
```
Trains all models, prints MAPE comparison, saves best model to `outputs/`.

### Step 5 — Launch Streamlit dashboard
```bash
streamlit run 04_streamlit_app.py
```
Open `http://localhost:8501`. Upload inventory file → click Forecast → view results.

### Run tests
```bash
pytest tests/ -v
```

---

## Dataset

Hospital pharmacy billing records from a single facility.

| Column | Description |
|---|---|
| Patient_ID | Patient identifier (categorical) |
| Dateofbill | Date of dispensing (datetime) |
| Typeofsales | Direct / Return |
| Specialisation | Doctor specialisation |
| Dept | Department1, Department2, Department3 |
| Formulation | Tablet, Syrup, Injection, etc. |
| DrugName | Medication name |
| SubCat / SubCat1 | Drug subcategory |
| Quantity | Units dispensed — **forecast target** |
| ReturnQuantity | Units returned |
| Final_Cost / Final_Sales | Cost and revenue |

> Dataset not committed — proprietary hospital data.
> Update `DATA_PATH` in `01_data_preprocessing.py` to use your own file.

---

## Data Preprocessing

**Type casting** — `Patient_ID` cast to string, `Dateofbill` cast to datetime64.

**Duplicate removal** — exact duplicates dropped, first occurrence kept.

**Missing value imputation** — group-based mode imputation. Columns `Formulation`, `DrugName`, `SubCat`, `SubCat1` filled with most frequent value in each `Typeofsales × Specialisation × Dept` group. Global mode imputation would be wrong here — formulation types vary significantly by department.

**Added columns** — `bill_of_month`, `bill_of_quarter`, `weekofbill` for EDA and time series aggregation.

---

## EDA Highlights

13 charts generated to `outputs/figures/`:

- Monthly and quarterly quantity sold by department and formulation
- Return quantity analysis — high return rates flag potential overprescription
- Department-exclusive drug analysis — some drugs dispensed only by one department
- Top 10 drugs by volume, top 5 by return rate
- Weekly time series — clear seasonal oscillation pattern
- ACF/PACF plots — used to determine SARIMAX p=4, q=10 parameters
- Outlier box plots — outliers preserved (seasonal demand spikes, not errors)

**Key outlier decision:** Quantity outliers cluster in specific weeks (festival seasons, monsoon period). These are genuine demand spikes and are **not removed**. This is why `RobustScaler` was used instead of `StandardScaler` — RobustScaler uses median and IQR, which are not distorted by these spikes.

---

## Model Comparison — 13 Models

| Model | MAPE (%) |
|---|---|
| Linear Model | 13.56 |
| Exponential Model | 13.76 |
| Quadratic Model | — |
| Additive Seasonality | — |
| Moving Average | 11.10 |
| Simple Exponential Smoothing | 13.85 |
| Holt-Winters | 17.77 |
| ARIMA | 11.45 |
| SARIMA | 13.64 |
| **SARIMAX** | **5.84** |
| FTS (Fuzzy Time Series) | 10.32 |
| GRU | 12.54 |
| LSTM | 12.87 |
| RNN | 11.05 |
| VAR | 17.92 |

Full results: `outputs/MAPE_Values.csv`

SARIMAX outperformed all models including GRU, LSTM, and RNN because the exogenous variables (drug category, department, formulation) add predictive signal that pure time-series models cannot capture.

---

## SARIMAX Model

**Parameters:** `SARIMAX(4, 1, 10)(1, 0, 1, 52)`

| Parameter | Value | Meaning |
|---|---|---|
| p=4 | AR order | Uses last 4 weeks' actual values |
| d=1 | Differencing | Removes non-stationarity (ADF test confirmed) |
| q=10 | MA order | Uses last 10 weeks' forecast errors |
| P=1 | Seasonal AR | Seasonal autoregressive order |
| D=0 | Seasonal diff | Not needed |
| Q=1 | Seasonal MA | Seasonal moving average order |
| S=52 | Period | Weekly data with yearly seasonality |

**Why not SARIMA?** SARIMA achieved MAPE = 13.64%. Adding exogenous variables (department, formulation type, drug subcategory) as preprocessing inputs dropped MAPE to 5.84% — a 57% improvement.

**Exogenous feature preprocessing:**
- `RobustScaler` on numerical columns (resistant to seasonal outliers)
- `OneHotEncoder` on categorical columns (Dept, Formulation, SubCat1, weekofbill)
- `ColumnTransformer` combining both — fitted once, saved as `preprocess_fit.pkl`

---

## Streamlit Dashboard

Live deployment screenshot: `outputs/deployment_screenshot.png`

**Features:**
- Upload any CSV or Excel inventory file via sidebar
- One-click SARIMAX forecast generation
- Actual vs Predicted results table with blue gradient color coding
- Forecast vs actual line chart (blue = actual, red = predicted)
- Optional MySQL save of forecast results
- CSV download of forecast output

---

## Project Structure

```
medical-inventory-optimization/
|
|-- 01_data_preprocessing.py     load, clean, type cast, impute, add EDA columns
|-- 02_eda.py                     13 EDA charts + Sweetviz auto-report
|-- 03_model_building.py          all 13 models, MAPE comparison, save best model
|-- 04_streamlit_app.py           Streamlit deployment dashboard
|
|-- tests/
|   |-- test_preprocessing.py     9 tests for data cleaning logic
|   `-- test_model.py             8 tests for preprocessing pipeline and metrics
|
|-- outputs/
|   |-- figures/                  13 EDA and result charts (PNG)
|   |-- MAPE_Values.csv           model comparison results (all 13 models)
|   `-- deployment_screenshot.png live Streamlit app screenshot
|
|-- .github/workflows/tests.yml   CI: runs pytest on every push
|-- requirements.txt
|-- .gitignore
`-- README.md
```

---

## Technical Stack

| Tool | Purpose |
|---|---|
| Python | All analysis and modeling |
| Pandas, NumPy | Data cleaning, aggregation, feature engineering |
| Matplotlib, Seaborn | All 13 EDA and result charts |
| Scikit-learn | RobustScaler, OneHotEncoder, ColumnTransformer, MAPE metric |
| Statsmodels | SARIMAX, ARIMA, ADF test, ACF/PACF, SES, Holt-Winters, VAR |
| TensorFlow/Keras | GRU, LSTM, SimpleRNN models |
| skfuzzy | Fuzzy Time Series (FTS) model |
| Streamlit | Web dashboard deployment |
| SQLAlchemy + MySQL | Saving forecast results to database |
| Sweetviz | Auto EDA HTML report |
| Dtale | Interactive browser EDA |
| Joblib | Save and load trained model (.pkl) |
| Pytest | 17 unit tests |
| GitHub Actions | CI: automated test run on every push |

---

*Data Science Internship Project — 360DigiTMG, Hyderabad (Jul 2023 – Jan 2024)*
*Dharani Bhumireddy — MS Data Science, University at Albany, SUNY*
