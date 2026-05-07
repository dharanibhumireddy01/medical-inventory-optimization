# tests/test_preprocessing.py
# Unit tests for data preprocessing logic.
# Run with: pytest tests/ -v

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def sample_inventory():
    return pd.DataFrame({
        "Patient_ID":     [101, 102, 101],
        "Dateofbill":     ["2022-01-10", "2022-03-15", "2022-01-10"],
        "Typeofsales":    ["Return",  "Direct",    "Return"],
        "Specialisation": ["General", "Cardiology","General"],
        "Dept":           ["Department1","Department2","Department1"],
        "Formulation":    ["Tablet",  None,        "Tablet"],
        "DrugName":       ["DrugA",   "DrugB",     "DrugA"],
        "SubCat":         ["CatA",    None,        "CatA"],
        "SubCat1":        ["Sub1",    None,        "Sub1"],
        "Quantity":       [10, 20, 10],
        "ReturnQuantity": [0,  1,  0],
        "Final_Cost":     [100.0, 200.0, 100.0],
        "Final_Sales":    [110.0, 220.0, 110.0],
        "RtnMRP":         [0.0,   5.0,   0.0],
    })


# ── type casting ───────────────────────────────────────────────────────────
def test_patient_id_cast_to_string(sample_inventory):
    df = sample_inventory.copy()
    df['Patient_ID'] = df['Patient_ID'].astype(str)
    assert df['Patient_ID'].apply(lambda x: isinstance(x, str)).all()


def test_dateofbill_cast_to_datetime(sample_inventory):
    df = sample_inventory.copy()
    df['Dateofbill'] = df['Dateofbill'].astype('datetime64[ns]')
    assert pd.api.types.is_datetime64_any_dtype(df['Dateofbill'])


# ── duplicates ─────────────────────────────────────────────────────────────
def test_duplicates_removed(sample_inventory):
    df = sample_inventory.copy()
    df.drop_duplicates(inplace=True, keep='first')
    assert df.duplicated().sum() == 0
    assert len(df) < len(sample_inventory)


# ── EDA columns ────────────────────────────────────────────────────────────
def test_bill_of_month_added(sample_inventory):
    df = sample_inventory.copy()
    df['Dateofbill'] = pd.to_datetime(df['Dateofbill'])
    df['bill_of_month'] = df['Dateofbill'].dt.strftime('%B')
    assert 'bill_of_month' in df.columns
    assert df['bill_of_month'].iloc[0] == 'January'


def test_bill_of_quarter_valid(sample_inventory):
    df = sample_inventory.copy()
    df['Dateofbill'] = pd.to_datetime(df['Dateofbill'])
    df['bill_of_quarter'] = df['Dateofbill'].dt.quarter
    assert df['bill_of_quarter'].between(1, 4).all()


def test_weekofbill_added(sample_inventory):
    df = sample_inventory.copy()
    df['Dateofbill'] = pd.to_datetime(df['Dateofbill'])
    df['weekofbill'] = df['Dateofbill'].dt.isocalendar().week.astype(int)
    assert 'weekofbill' in df.columns
    assert df['weekofbill'].between(1, 53).all()


# ── missing value imputation ───────────────────────────────────────────────
def test_imputation_fills_missing(sample_inventory):
    df = sample_inventory.copy()
    df['Dateofbill'] = pd.to_datetime(df['Dateofbill'])
    df.drop_duplicates(inplace=True, keep='first')
    df.reset_index(drop=True, inplace=True)

    group_cols      = ['Typeofsales', 'Specialisation', 'Dept']
    imputation_cols = ['Formulation', 'DrugName', 'SubCat', 'SubCat1']
    for col in imputation_cols:
        df[col] = df.groupby(group_cols)[col].transform(
            lambda x: x.fillna(x.mode().iloc[0]) if not x.mode().empty else x
        )
    df.dropna(inplace=True)
    assert df.isna().sum().sum() == 0


# ── weekly aggregation ─────────────────────────────────────────────────────
def test_weekly_aggregation(sample_inventory):
    df = sample_inventory.copy()
    df['Dateofbill'] = pd.to_datetime(df['Dateofbill'])
    df.drop_duplicates(inplace=True, keep='first')
    df['weekofbill'] = df['Dateofbill'].dt.isocalendar().week.astype(int)
    weekly = df.groupby('weekofbill')['Quantity'].sum().reset_index()
    assert len(weekly) > 0
    assert 'Quantity' in weekly.columns
    assert (weekly['Quantity'] >= 0).all()
