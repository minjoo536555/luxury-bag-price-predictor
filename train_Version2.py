import argparse
import math
import os
from pathlib import Path
from urllib.request import Request, urlopen

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


DATA_URL = (
    "https://huggingface.co/datasets/The-data-company/"
    "Luxury-Resale-Catalog/resolve/main/items.parquet"
)

FEATURES = ["brand", "subcategory", "title"]
VALID_SUBCATEGORIES = {
    "backpacks",
    "bucket-bags",
    "clutches",
    "crossbody-bags",
    "evening-bags",
    "garment-covers",
    "handle-bags",
    "hobos",
    "luggage-and-travel",
    "messenger-bags",
    "mini-bags",
    "portfolios-and-pouches",
    "satchels",
    "shoulder-bags",
    "totes",
    "toiletry-bags",
    "waist-bags",
    "weekenders",
    "briefcases",
}
MIN_BRAND_LISTINGS = 100
REQUIRED_COLUMNS = [
    "item_id",
    "category",
    "currency_code",
    "brand",
    "subcategory",
    "title",
    "price_cents",
]


def download_dataset(destination: Path) -> None:
    """Download the public Parquet file if it is not already present."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = destination.with_suffix(destination.suffix + ".part")
    request = Request(DATA_URL, headers={"User-Agent": "bag-price-prediction/1.0"})

    print(f"Downloading dataset to {destination} ...")
    try:
        with urlopen(request, timeout=60) as response:
            with temporary_path.open("wb") as output:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
        os.replace(temporary_path, destination)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def clean_dataset(data_path: Path) -> pd.DataFrame:
    df = pd.read_parquet(data_path)
    raw_listing_count = len(df)

    missing_columns = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing_columns:
        raise ValueError(
            "Parquet 파일에 필요한 열이 없습니다: "
            + ", ".join(missing_columns)
        )

    df = df[REQUIRED_COLUMNS].copy()

    # Strip whitespace and normalize text columns before filtering.
    text_columns = [
        "item_id",
        "category",
        "currency_code",
        "brand",
        "subcategory",
        "title",
    ]
    for column in text_columns:
        df[column] = df[column].astype("string").str.strip()

    df["category_normalized"] = df["category"].str.casefold()
    df["currency_normalized"] = df["currency_code"].str.upper()
    df["price_cents"] = pd.to_numeric(df["price_cents"], errors="coerce")

    # Keep only handbag/bag listings in USD with usable prediction fields.
    df = df[
        df["category_normalized"].isin({"handbags", "bags"})
        & df["currency_normalized"].eq("USD")
        & df["price_cents"].gt(0)
    ].copy()

    for column in text_columns:
        df = df[df[column].notna() & df[column].ne("")]

    # Remove duplicate listings by item ID after invalid rows have been excluded.
    df = df.drop_duplicates(subset=["item_id"], keep="first").copy()

    before_category_filter = len(df)
    df = df[df["subcategory"].isin(VALID_SUBCATEGORIES)].copy()

    brand_counts = df["brand"].value_counts()
    supported_brands = brand_counts[
        brand_counts >= MIN_BRAND_LISTINGS
    ].index
    df = df[df["brand"].isin(supported_brands)].copy()

    print(f"Raw listings: {raw_listing_count:,}")
    print(
        "Listings before subcategory/brand filters: "
        f"{before_category_filter:,}"
    )
    print(f"Listings after subcategory/brand filters: {len(df):,}")
    print(f"Supported brands (at least {MIN_BRAND_LISTINGS} listings): {len(supported_brands):,}")

    df["price_usd"] = df["price_cents"] / 100.0
    return df[FEATURES + ["price_usd"]].reset_index(drop=True)


def build_model() -> Pipeline:
    preprocessing = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=2,
                ),
                ["brand", "subcategory", "title"],
            )
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=300,
                    min_samples_leaf=2,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def build_ridge_model(log_target: bool = False) -> Pipeline | TransformedTargetRegressor:
    preprocessing = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", min_frequency=2),
                ["brand", "subcategory"],
            ),
            (
                "title_tfidf",
                TfidfVectorizer(ngram_range=(1, 2), min_df=2),
                "title",
            ),
        ]
    )
    pipeline = Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            ("regressor", Ridge(solver="lsqr")),
        ]
    )
    if log_target:
        return TransformedTargetRegressor(
            regressor=pipeline,
            func=np.log1p,
            inverse_func=np.expm1,
        )
    return pipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Luxury resale handbag price model training"
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("items.parquet"),
        help="Parquet path; downloaded from Hugging Face if missing",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/bag_price_model.joblib"),
        help="Where to save the model and selection options",
    )
    args = parser.parse_args()

    if not args.data.exists():
        download_dataset(args.data)

    df = clean_dataset(args.data)
    if len(df) < 6:
        raise ValueError(
            f"정제 후 데이터가 {len(df)}개입니다. "
            "3겹 교차검증과 테스트 평가를 위해 유효한 매물이 최소 6개 필요합니다."
        )

    X = df[FEATURES]
    y = df["price_usd"]

    # Keep at least two rows in the test set so R² can be computed.
    test_count = max(2, math.ceil(len(df) * 0.2))
    test_count = min(test_count, len(df) - 1)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_count,
        random_state=42,
    )

    cv = KFold(n_splits=3, shuffle=True, random_state=42)
    candidates: list[
        tuple[str, Pipeline | TransformedTargetRegressor, float]
    ] = []

    baseline_cv_r2 = cross_val_score(
        build_model(),
        X_train,
        y_train,
        cv=cv,
        scoring="r2",
        n_jobs=1,
    ).mean()
    candidates.append(("RandomForestRegressor", build_model(), baseline_cv_r2))
    print(f"RandomForestRegressor 3-fold CV R²: {baseline_cv_r2:.4f}")

    alpha_values = [0.1, 1.0, 10.0, 100.0, 1000.0]
    for label, log_target in (
        ("Ridge", False),
        ("Log-price Ridge", True),
    ):
        estimator = build_ridge_model(log_target=log_target)
        alpha_parameter = (
            "regressor__regressor__alpha"
            if log_target
            else "regressor__alpha"
        )
        search = GridSearchCV(
            estimator,
            param_grid={alpha_parameter: alpha_values},
            scoring="r2",
            cv=cv,
            n_jobs=1,
            refit=True,
        )
        search.fit(X_train, y_train)
        best_estimator = search.best_estimator_
        best_alpha = search.best_params_[alpha_parameter]
        cv_r2 = search.best_score_
        candidates.append((label, best_estimator, cv_r2))
        print(
            f"{label} best alpha: {best_alpha:g} | "
            f"3-fold CV R²: {cv_r2:.4f}"
        )

    selected_name, model, selected_cv_r2 = max(
        candidates,
        key=lambda candidate: candidate[2],
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    print(f"Selected model: {selected_name}")
    print(f"Selected 3-fold CV R²: {selected_cv_r2:.4f}")
    print(f"Test R²:  {r2_score(y_test, predictions):.4f}")
    print(f"Test MAE: ${mean_absolute_error(y_test, predictions):,.2f} USD")
    print(f"Clean listings: {len(df):,}")
    print(f"Train rows: {len(X_train):,} | Test rows: {len(X_test):,}")

    # Only expose choices represented in the training data.
    options = (
        X_train.drop_duplicates()
        .sort_values(FEATURES)
        .to_dict(orient="records")
    )

    artifact = {
        "model": model,
        "features": FEATURES,
        "options": options,
        "target": "price_usd",
        "model_name": selected_name,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, args.output)
    print(f"Model and selection options saved to: {args.output}")


if __name__ == "__main__":
    main()