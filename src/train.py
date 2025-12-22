import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge

DATA_PATH = "data/processed/sales_clean.csv"
MODEL_PATH = "models/model.joblib"

def main():
    df = pd.read_csv(DATA_PATH)

    y = df["sales"]
    X = df.drop(columns=["sales"])

    # Identify columns types
    cat_cols = [c for c in X.columns if X[c].dtype == "object"]
    num_cols = [c for c in X.columns if c not in cat_cols]

    # Preprocessor
    numeric_transformer = Pipeline(steps=[
        ("impunter", SimpleImputer(strategy="median")),
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
            ("cat", categorical_transformer, cat_cols),
        ]
    )

    # Model (simple + strong baseline)
    model = Ridge(alpha=1.0, random_state=42)

    clf = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    clf.fit(X_train, y_train)

    os.makedirs("models", exist_ok=True)
    joblib.dump(clf, MODEL_PATH)

    print(f"Model saved to {MODEL_PATH}")
    print(f"Train size: {len(X_train)} | Test size: {len(X_test)}")

    if __name__ == "__main__":
        main()