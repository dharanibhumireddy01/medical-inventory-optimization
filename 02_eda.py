# 02_eda.py
# Medical Inventory Optimization — Exploratory Data Analysis
#
# Generates all EDA charts:
#   - Monthly and quarterly quantity sold (by dept, formulation)
#   - Return quantity analysis
#   - Department-exclusive drug analysis
#   - Top 10 drugs sold and top 5 by return rate
#   - Weekly time series with ACF/PACF plots
#   - Auto EDA using Sweetviz
#
# Run after 01_data_preprocessing.py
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
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

os.makedirs("outputs/figures", exist_ok=True)

# ── load cleaned data ──────────────────────────────────────────────────────
inventory = pd.read_csv("outputs/medical_inventory_cleaned.csv",
                        parse_dates=['Dateofbill'])
print(f"Loaded cleaned data: {inventory.shape}")

MONTH_ORDER = list(calendar.month_name)[1:]

# ─────────────────────────────────────────────────────────────────────────
# SECTION 1: Monthly Quantity Analysis
# ─────────────────────────────────────────────────────────────────────────

# monthly quantity sold — overall
fig, ax = plt.subplots(figsize=(12, 5))
sns.barplot(x='bill_of_month', y='Quantity', data=inventory,
            estimator=sum, order=MONTH_ORDER, ax=ax)
ax.set_title("Monthly Total Quantity Sold")
ax.set_xlabel("Month")
ax.set_ylabel("Total Quantity")
ax.tick_params(axis='x', rotation=30)
plt.tight_layout()
plt.savefig("outputs/figures/01_monthly_quantity_overall.png", dpi=150)
plt.close()

# monthly quantity by department
fig, ax = plt.subplots(figsize=(14, 5))
sns.barplot(x='bill_of_month', y='Quantity', data=inventory,
            estimator=sum, order=MONTH_ORDER, hue='Dept', ax=ax)
ax.set_title("Monthly Quantity Sold by Department")
ax.tick_params(axis='x', rotation=30)
plt.tight_layout()
plt.savefig("outputs/figures/02_monthly_quantity_by_dept.png", dpi=150)
plt.close()

# monthly quantity by formulation
fig, ax = plt.subplots(figsize=(14, 5))
sns.barplot(x='bill_of_month', y='Quantity', data=inventory,
            estimator=sum, order=MONTH_ORDER, hue='Formulation', ax=ax)
ax.set_title("Monthly Quantity Sold by Formulation")
ax.tick_params(axis='x', rotation=30)
plt.tight_layout()
plt.savefig("outputs/figures/03_monthly_quantity_by_formulation.png", dpi=150)
plt.close()

# ─────────────────────────────────────────────────────────────────────────
# SECTION 2: Quarterly Analysis
# ─────────────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Quarterly Quantity Analysis", fontweight='bold')

sns.barplot(x='bill_of_quarter', y='Quantity', data=inventory,
            estimator=sum, ax=axes[0])
axes[0].set_title("Overall")

sns.barplot(x='bill_of_quarter', y='Quantity', data=inventory,
            estimator=sum, hue='Dept', ax=axes[1])
axes[1].set_title("By Department")

sns.barplot(x='bill_of_quarter', y='Quantity', data=inventory,
            estimator=sum, hue='Formulation', ax=axes[2])
axes[2].set_title("By Formulation")

plt.tight_layout()
plt.savefig("outputs/figures/04_quarterly_quantity.png", dpi=150)
plt.close()

# ─────────────────────────────────────────────────────────────────────────
# SECTION 3: Return Quantity Analysis
# ─────────────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(1, 2, figsize=(16, 5))
fig.suptitle("Monthly Return Quantity Analysis", fontweight='bold')

sns.barplot(x='bill_of_month', y='ReturnQuantity', data=inventory,
            estimator=sum, order=MONTH_ORDER, hue='Dept', ax=axes[0])
axes[0].set_title("Returns by Department")
axes[0].tick_params(axis='x', rotation=30)

sns.barplot(x='bill_of_month', y='ReturnQuantity', data=inventory,
            estimator=sum, order=MONTH_ORDER, hue='Formulation', ax=axes[1])
axes[1].set_title("Returns by Formulation")
axes[1].tick_params(axis='x', rotation=30)

plt.tight_layout()
plt.savefig("outputs/figures/05_return_quantity.png", dpi=150)
plt.close()

# ─────────────────────────────────────────────────────────────────────────
# SECTION 4: Department-Exclusive Drug Analysis
# ─────────────────────────────────────────────────────────────────────────

dept1 = inventory[inventory['Dept'] == 'Department1']['DrugName'].unique()
dept2 = inventory[inventory['Dept'] == 'Department2']['DrugName'].unique()
dept3 = inventory[inventory['Dept'] == 'Department3']['DrugName'].unique()

# drugs exclusive to each department
dept3_only = [d for d in dept3 if d not in np.append(dept1, dept2)]
dept1_only = [d for d in dept1 if d not in np.append(dept2, dept3)]
dept2_only = [d for d in dept2 if d not in np.append(dept1, dept3)]
combined   = set(dept1) & set(dept2) & set(dept3)

print(f"Drugs in all 3 departments : {len(combined)}")
print(f"Dept1-exclusive drugs      : {len(dept1_only)}")
print(f"Dept2-exclusive drugs      : {len(dept2_only)}")
print(f"Dept3-exclusive drugs      : {len(dept3_only)}")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Department-Exclusive Drug Quarterly Sales", fontweight='bold')

if dept3_only:
    sns.barplot(x='bill_of_quarter', y='Quantity',
                data=inventory[inventory['DrugName'].isin(dept3_only)],
                estimator=sum, hue='Dept', ax=axes[0])
    axes[0].set_title("Dept3-Exclusive Drugs")

if dept1_only:
    sns.barplot(x='bill_of_quarter', y='Quantity',
                data=inventory[inventory['DrugName'].isin(dept1_only)],
                estimator=sum, hue='Dept', ax=axes[1])
    axes[1].set_title("Dept1-Exclusive Drugs")

plt.tight_layout()
plt.savefig("outputs/figures/06_dept_exclusive_drugs.png", dpi=150)
plt.close()

# ─────────────────────────────────────────────────────────────────────────
# SECTION 5: Top Drugs Analysis
# ─────────────────────────────────────────────────────────────────────────

top10_sold   = inventory.groupby('DrugName')['Quantity'].sum().sort_values(ascending=False)[:10]
top5_returns = (inventory.groupby('DrugName')['ReturnQuantity'].sum() /
                inventory['ReturnQuantity'].sum()).sort_values(ascending=False)[:5]
top5_subcat  = (inventory.groupby('SubCat')['Quantity'].sum() /
                inventory['Quantity'].sum()).sort_values(ascending=False)[:5]
top5_spec    = (inventory.groupby('Specialisation')['Quantity'].sum() /
                inventory['Quantity'].sum()).sort_values(ascending=False)[:5]

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle("Drug Sales and Returns Analysis", fontweight='bold')

axes[0].barh(top10_sold.index, top10_sold.values, color='#2E86AB')
axes[0].set_title("Top 10 Drugs by Total Quantity Sold")
axes[0].set_xlabel("Total Quantity")

axes[1].bar(top5_returns.index, top5_returns.values * 100, color='#E84855')
axes[1].set_title("Top 5 Drugs by Return Rate (%)")
axes[1].set_ylabel("Return Rate (%)")
axes[1].tick_params(axis='x', rotation=30)

plt.tight_layout()
plt.savefig("outputs/figures/07_top_drugs_analysis.png", dpi=150)
plt.close()

# ─────────────────────────────────────────────────────────────────────────
# SECTION 6: Department Share Charts
# ─────────────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Department Share of Total Quantity and Returns", fontweight='bold')

(inventory.groupby('Dept')['Quantity'].sum() /
 inventory['Quantity'].sum()).plot(kind='bar', ax=axes[0], color='#2E86AB')
axes[0].set_title("Quantity Share by Department")
axes[0].set_ylabel("Share")
axes[0].tick_params(axis='x', rotation=0)

(inventory.groupby('Dept')['ReturnQuantity'].sum() /
 inventory['ReturnQuantity'].sum()).plot(kind='bar', ax=axes[1], color='#E84855')
axes[1].set_title("Return Share by Department")
axes[1].set_ylabel("Share")
axes[1].tick_params(axis='x', rotation=0)

plt.tight_layout()
plt.savefig("outputs/figures/08_department_share.png", dpi=150)
plt.close()

# ─────────────────────────────────────────────────────────────────────────
# SECTION 7: Outlier Analysis (box plots)
# ─────────────────────────────────────────────────────────────────────────
# Based on the box plot analysis, outliers were NOT removed because they
# represent real seasonal demand spikes (festival periods, disease outbreaks).
# This is why RobustScaler was used in the SARIMAX preprocessing pipeline.

fig, ax = plt.subplots(figsize=(14, 6))
inventory[['Quantity', 'ReturnQuantity', 'Final_Cost', 'Final_Sales', 'RtnMRP']].plot(
    kind='box', subplots=True, layout=(1, 5), figsize=(18, 6),
    title="Outlier Analysis — Numeric Variables"
)
plt.subplots_adjust(wspace=0.5)
plt.savefig("outputs/figures/09_outlier_boxplots.png", dpi=150, bbox_inches='tight')
plt.close()

# ─────────────────────────────────────────────────────────────────────────
# SECTION 8: Weekly Time Series and ACF/PACF
# ─────────────────────────────────────────────────────────────────────────

inventory.sort_values(by='Dateofbill', inplace=True)
inventory['weekofbill'] = inventory['Dateofbill'].dt.isocalendar().week.astype(int)
inventory_week = inventory.groupby('weekofbill')['Quantity'].sum().reset_index()

# cyclical encoding of week
inventory_week['week_sin'] = np.sin(2 * np.pi * inventory_week['weekofbill'] / 52.0)
inventory_week['week_cos'] = np.cos(2 * np.pi * inventory_week['weekofbill'] / 52.0)

# weekly time series plot
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(inventory_week['weekofbill'], inventory_week['Quantity'],
        color='#2E86AB', linewidth=1.5)
ax.set_title("Weekly Medication Demand — Full Period", fontweight='bold')
ax.set_xlabel("Week of Year")
ax.set_ylabel("Total Quantity Dispensed")
plt.tight_layout()
plt.savefig("outputs/figures/10_weekly_timeseries.png", dpi=150)
plt.close()

# ACF and PACF plots — used to determine SARIMAX (p, q) parameters
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
plot_acf(inventory_week['Quantity'],  lags=25, ax=axes[0])
plot_pacf(inventory_week['Quantity'], lags=25, ax=axes[1])
axes[0].set_title("ACF — Used to identify MA order (q=10)")
axes[1].set_title("PACF — Used to identify AR order (p=4)")
plt.tight_layout()
plt.savefig("outputs/figures/11_acf_pacf.png", dpi=150)
plt.close()

# ─────────────────────────────────────────────────────────────────────────
# SECTION 9: Auto EDA — Sweetviz
# ─────────────────────────────────────────────────────────────────────────
# Generates a full interactive HTML EDA report

try:
    import sweetviz
    report = sweetviz.analyze(inventory)
    report.show_html("outputs/inventory_eda_report.html")
    print("Sweetviz report saved: outputs/inventory_eda_report.html")
except ImportError:
    print("Sweetviz not installed. Run: pip install sweetviz")

# save weekly data for model training
inventory_week.to_csv("outputs/weekly_inventory.csv", index=False)
print("Saved: outputs/weekly_inventory.csv")
print("All EDA charts saved to: outputs/figures/")
