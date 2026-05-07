# tests/test_model.py
# Unit tests for model preparation logic.
# Run with: pytest tests/ -v

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn import metrics


@pytest.fixture
def weekly_df():
    np.random.seed(42)
    n = 52
    return pd.DataFrame({
        "weekofbill": range(1, n+1),
        "Quantity":   np.random.randint(400, 900, n),
        "num_feat":   np.random.uniform(0, 1, n),
    })


@pytest.fixture
def sample_sarimax_features():
    np.random.seed(42)
    n = 52
    return pd.DataFrame({
        "weekofbill":  range(1, n+1),
        "Quantity":    np.random.randint(400, 900, n),
        "num_feat1":   np.random.uniform(0, 5, n),
        "num_feat2":   np.random.uniform(0, 2, n),
        "cat_feat":    np.random.choice(["A", "B", "C"], n),
    })


# ── preprocessing pipeline ────────────────────────────────────────────────
def test_robust_scaler_fits(sample_sarimax_features):
    df = sample_sarimax_features[["num_feat1", "num_feat2"]]
    scaler = RobustScaler()
    scaled = scaler.fit_transform(df)
    assert scaled.shape == df.shape


def test_column_transformer_fits(sample_sarimax_features):
    df          = sample_sarimax_features.drop(
        ["weekofbill", "Quantity"], axis=1)
    numerical   = df.select_dtypes(['float64', 'int64']).columns.tolist()
    categorical = df.select_dtypes(['object']).columns.tolist()

    num_pipe = Pipeline([('scaling',  RobustScaler())])
    cat_pipe = Pipeline([('encoding', OneHotEncoder())])
    ct = ColumnTransformer([
        ('scaling',  num_pipe, numerical),
        ('encoding', cat_pipe, categorical)
    ], remainder='passthrough')

    result = ct.fit_transform(df)
    # output columns >= input columns (OHE expands categories)
    assert result.shape[0] == len(df)
    assert result.shape[1] >= len(numerical)


# ── cyclical encoding ─────────────────────────────────────────────────────
def test_week_sin_range(weekly_df):
    weekly_df['week_sin'] = np.sin(
        2 * np.pi * weekly_df['weekofbill'] / 52.0)
    assert weekly_df['week_sin'].between(-1, 1).all()


def test_week_cos_range(weekly_df):
    weekly_df['week_cos'] = np.cos(
        2 * np.pi * weekly_df['weekofbill'] / 52.0)
    assert weekly_df['week_cos'].between(-1, 1).all()


# ── MAPE metric ────────────────────────────────────────────────────────────
def test_mape_perfect_prediction(weekly_df):
    mape = metrics.mean_absolute_percentage_error(
        weekly_df['Quantity'], weekly_df['Quantity'])
    assert mape == 0.0


def test_mape_is_positive():
    y_true = np.array([500, 600, 700, 800])
    y_pred = np.array([480, 620, 680, 810])
    mape = metrics.mean_absolute_percentage_error(y_true, y_pred)
    assert mape >= 0


def test_rmse_is_positive():
    y_true = np.array([500, 600, 700])
    y_pred = np.array([510, 590, 710])
    rmse = np.sqrt(metrics.mean_squared_error(y_true, y_pred))
    assert rmse >= 0


# ── weekly aggregation for SARIMAX ────────────────────────────────────────
def test_weekly_groupby_sum(sample_sarimax_features):
    df = sample_sarimax_features.copy()
    weekly = df.groupby('weekofbill')['Quantity'].sum().reset_index()
    assert len(weekly) == len(df['weekofbill'].unique())
    assert (weekly['Quantity'] >= 0).all()


def test_no_nan_after_aggregation(sample_sarimax_features):
    df = sample_sarimax_features.copy()
    weekly = df.groupby('weekofbill')['Quantity'].sum().reset_index()
    assert weekly.isna().sum().sum() == 0
