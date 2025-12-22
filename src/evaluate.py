import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_PATH = "data/processed/sales_clean.csv"
MODEL_PATH = "models/model.joblib"

def main():
    df = pd.read_csv(DATA_PATH)
    y = df["sales"]
    X = df.drop(columns=["sales"])

    model = joblib.load(MODEL_PATH)

    preds = model.predict(X)

    mae = mean_absolute_error(y, preds)
    rmse = np.sqrt(mean_squared_error(y, preds))
    r2 = r2_score(y, preds)

    print("Evaluation on full dataset (quick check)")
    print(f"MAE : {mae:,.4f}")
    print(f"RMSE: {rmse:,.4f}")
    print(f"R2  : {r2:,.4f}")

if __name__ == "__main__":
    main()
