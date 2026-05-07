# 01_data_preprocessing.py
# Medical Inventory Optimization — Data Loading and Preprocessing
#
# This script handles:
#   - Loading the raw pharmacy inventory dataset
#   - Type casting (Patient_ID → string, Dateofbill → datetime)
#   - Removing duplicate records
#   - Group-based missing value imputation
#   - Adding EDA helper columns (month, quarter, week)
#
# Author : Dharani Bhumireddy
# Project: Medical Inventory Optimization — 360DigiTMG Internship
# Period : Jul 2023 – Jan 2024

import os
import calendar
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sqlalchemy import create_engine

# ── update these paths before running ─────────────────────────────────────
DATA_PATH = "Medical Inventory Optimaization Dataset.xlsx"
DB_USER   = "root"
DB_PASS   = "your_password"         # update this
DB_NAME   = "inventory_db"

# ── load data ──────────────────────────────────────────────────────────────
inventory = pd.read_excel(DATA_PATH)
print(f"Loaded: {inventory.shape}")

# optional: push to MySQL and read back
# engine = create_engine(f"mysql+pymysql://{DB_USER}:{DB_PASS}@localhost/{DB_NAME}")
# inventory.to_sql('pharmacy_tbl', con=engine, if_exists='replace', index=False, chunksize=1000)
# inventory = pd.read_sql_query("select * from pharmacy_tbl;", engine)

# ── type casting ───────────────────────────────────────────────────────────
# Patient_ID is categorical — stored as number, needs to be string
# Dateofbill is datetime — stored as object, needs conversion
inventory['Patient_ID'] = inventory['Patient_ID'].astype(str)
inventory['Dateofbill'] = inventory['Dateofbill'].astype('datetime64[ns]')

# ── remove duplicates ──────────────────────────────────────────────────────
print(f"Duplicates found: {inventory.duplicated().sum()}")
inventory.drop_duplicates(inplace=True, keep='first')
inventory.reset_index(drop=True, inplace=True)

# ── add EDA helper columns ────────────────────────────────────────────────
inventory['bill_of_month']   = inventory['Dateofbill'].dt.strftime('%B')
inventory['bill_of_quarter'] = inventory['Dateofbill'].dt.quarter
inventory['weekofbill']      = inventory['Dateofbill'].dt.isocalendar().week.astype(int)

# ── missing value imputation ──────────────────────────────────────────────
# Group-based mode imputation:
# Fill missing values in Formulation, DrugName, SubCat, SubCat1
# using the most frequent value in each Typeofsales + Specialisation + Dept group
print(f"Missing values before imputation:\n{inventory.isna().sum()}")

group_cols        = ['Typeofsales', 'Specialisation', 'Dept']
imputation_cols   = ['Formulation', 'DrugName', 'SubCat', 'SubCat1']

for col in imputation_cols:
    inventory[col] = inventory.groupby(group_cols)[col].transform(
        lambda x: x.fillna(x.mode().iloc[0]) if not x.mode().empty else x
    )

inventory.dropna(inplace=True)
inventory.reset_index(drop=True, inplace=True)
print(f"Missing values after imputation: {inventory.isna().sum().sum()}")
print(f"Final shape: {inventory.shape}")

# ── save cleaned data ──────────────────────────────────────────────────────
inventory.to_csv("outputs/medical_inventory_cleaned.csv", index=False)
print("Saved: outputs/medical_inventory_cleaned.csv")
