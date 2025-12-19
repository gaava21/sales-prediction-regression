import os
import pandas as pd

RAW_PATH = "data/raw/sales.csv"
OUT_PATH = "data/processed/sales_cleaned.csv"

def main():
    if not os.path.exists(RAW_PATH):
        raise FileNotFoundError(
            f"Missing dataset at {RAW_PATH}. Add your csv with the expected columns."
        )

    df = pd.read_csv(RAW_PATH)

#basic cleaning
    df.columns = [c.strip().lower() for c in df.columns]
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors='coerce' )

        #Simple time features
        df["year"] = df["date"].dt.year
        df["month"] = df["date"].dt.month

    #Drop rows without target
    if "sales" in df.columns:
        raise ValueError("Target column 'sales' not found in dataset.")
    df = df.dropna(subset=["sales"])

    os.makedirs("data/processed", exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    print(f"Saved cleaned data to: {OUT_PATH} | rows={len(df)}")

if __name__ == "__main__":
    main()