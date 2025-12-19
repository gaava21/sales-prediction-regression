# Sales Prediction (Regression) – End-to-End ML Baseline

## Objective
Predict monthly sales/revenue using a simple, explainable regression pipeline.

## What this project shows
- Data cleaning + feature engineering
- Train/test split with reproducible results
- Baseline model (Linear Regression / Ridge)
- Model evaluation (MAE, RMSE, R²)
- Business interpretation of drivers of sales

## Dataset
Input file: `data/raw/sales.csv`

Expected columns (example):
- date (YYYY-MM-DD)
- region (categorical)
- product (categorical)
- price (numeric)
- marketing_spend (numeric)
- units_sold (numeric)  (optional)
- sales (numeric)       (target)

## How to run
1) Install dependencies:
```bash
pip install -r requirements.txt
