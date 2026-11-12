#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Nested Cross-Validation (Outer 5-Fold, Inner 3-Fold with GridSearchCV)
for LGBMRegressor on rental.csv printing both R2 and MAE in Inner CV.

Writes rental_price_model_tro.pkl and model_metadata_tro.json. Set
RUN_TRO_CV=false to skip nested evaluation while still training the final model.
"""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

import joblib
import lightgbm
import numpy as np
import pandas as pd
import sklearn
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)

warnings.filterwarnings("ignore", message="Found unknown categories")

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT
MODEL_PATH = MODELS_DIR / "rental_price_model_tro.pkl"
META_PATH = MODELS_DIR / "model_metadata_tro.json"
RANDOM_STATE = 42
OUTER_SPLITS = 5
INNER_SPLITS = 3
RUN_TRO_CV = os.getenv("RUN_TRO_CV", "true").casefold() not in {"0", "false", "no"}
CATEGORY = "Phòng trọ"
TARGET = "price_vnd"
ID_COL = "list_id"
DEDUP_COLS = [
    "latitude",
    "longitude",
    "price_vnd",
    "size_m2",
    "furnishing_status",
]

FURN_ORDER = [
    "Không nội thất",
    "Nội thất cơ bản",
    "Đầy đủ nội thất",
    "Nội thất cao cấp",
]
LOG_COLS = ["size_m2"]
NUM_COLS = [
    "dist_to_cbd",
    "dist_to_beach",
    "dist_to_nearest_uni",
    "has_balcony",
    "has_elevator",
    "has_window",
]
FURN_COL = ["furnishing_status"]
CAT_COLS = ["ward_name", "nearest_beach_code", "nearest_uni_code"]
FEATURES = LOG_COLS + NUM_COLS + FURN_COL + CAT_COLS


def iqr_mask(
        series: pd.Series, k: float = 1.5, bounds: tuple[float, float] | None = None
) -> pd.Series:
    if bounds is None:
        q1, q3 = series.quantile([0.25, 0.75])
        spread = q3 - q1
        bounds = (q1 - k * spread, q3 + k * spread)
    return series.between(*bounds)


def filter_records(df: pd.DataFrame) -> pd.DataFrame:
    required = set(DEDUP_COLS + ["posted_date", "category_name", TARGET, ID_COL] + FEATURES)
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")

    df = df.loc[df["category_name"].eq(CATEGORY)].copy()
    df["posted_date"] = pd.to_datetime(
        df["posted_date"], format="mixed", errors="coerce"
    )
    df = df.loc[df["posted_date"].dt.year.eq(2026)].copy()
    df = df.drop_duplicates(subset=DEDUP_COLS, keep="first")

    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df["size_m2"] = pd.to_numeric(df["size_m2"], errors="coerce")
    df = df.loc[
        df[TARGET].gt(0)
        & df["size_m2"].gt(0)
        & df[ID_COL].notna()
        ].copy()
    df["furnishing_status"] = df["furnishing_status"].replace(
        "Không xác định", "Không nội thất"
    )
    return df.reset_index(drop=True)


def iqr_bounds(series: pd.Series, k: float = 1.5) -> tuple[float, float]:
    q1, q3 = series.quantile([0.25, 0.75])
    spread = q3 - q1
    return float(q1 - k * spread), float(q3 + k * spread)


def apply_training_iqr(df: pd.DataFrame, log_price_bounds, size_bounds):
    log_price = np.log(df[TARGET])
    return df.loc[
        iqr_mask(log_price, bounds=log_price_bounds)
        & iqr_mask(df["size_m2"], bounds=size_bounds)
        ].copy()


def make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "log_size",
                Pipeline(
                    [
                        (
                            "log",
                            FunctionTransformer(
                                np.log, feature_names_out="one-to-one"
                            ),
                        ),
                        ("scale", StandardScaler()),
                    ]
                ),
                LOG_COLS,
            ),
            ("num", StandardScaler(), NUM_COLS),
            (
                "furn",
                Pipeline(
                    [
                        (
                            "ordinal",
                            OrdinalEncoder(categories=[FURN_ORDER]),
                        ),
                        ("scale", StandardScaler()),
                    ]
                ),
                FURN_COL,
            ),
            (
                "categorical",
                OneHotEncoder(
                    drop="first",
                    handle_unknown="infrequent_if_exist",
                    min_frequency=10,
                    sparse_output=False,
                ),
                CAT_COLS,
            ),
        ],
        verbose_feature_names_out=False,
    )


def make_lgbm_estimator() -> TransformedTargetRegressor:
    return TransformedTargetRegressor(
        regressor=Pipeline(
            [
                ("prep", make_preprocessor()),
                ("model", LGBMRegressor(random_state=RANDOM_STATE, n_jobs=1, verbose=-1)),
            ]
        ),
        func=np.log,
        inverse_func=np.exp,
    )


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Tải và lọc dữ liệu cơ bản từ rental.csv
    csv_path = ROOT / "rental.csv"
    print(f"Đang tải và xử lý dữ liệu từ {csv_path.name}...")
    raw_df = pd.read_csv(csv_path)
    clean_df = filter_records(raw_df)

    # Lọc IQR ban đầu trên toàn bộ để loại bỏ outlier thô
    global_log_price_bounds = iqr_bounds(np.log(clean_df[TARGET]))
    global_size_bounds = iqr_bounds(clean_df["size_m2"])
    data_filtered = apply_training_iqr(clean_df, global_log_price_bounds, global_size_bounds).reset_index(drop=True)
    print(f"Tổng số mẫu hợp lệ sau lọc IQR: {len(data_filtered)}")

    # 2. Thiết lập Outer và Inner Loop cho Nested CV
    inner_cv = KFold(n_splits=INNER_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    # Không gian siêu tham số cần tinh chỉnh qua Inner CV
    param_grid = {
        "regressor__model__n_estimators": [100, 200],
        "regressor__model__learning_rate": [0.03, 0.05, 0.1],
        "regressor__model__num_leaves": [31, 50],
    }

    # Đánh giá đa chỉ số trong Inner CV: R2 và MAE
    scoring_metrics = {
        "r2": "r2",
        "mae": "neg_mean_absolute_error",
    }

    outer_results = []
    oof_actual = []
    oof_pred = []
    if RUN_TRO_CV:
        outer_cv = KFold(n_splits=OUTER_SPLITS, shuffle=True, random_state=RANDOM_STATE)
        print(f"\n--- BẮT ĐẦU NESTED CROSS-VALIDATION ({OUTER_SPLITS} Outer x {INNER_SPLITS} Inner Folds) ---")
        outer_splits = outer_cv.split(data_filtered)
    else:
        print("\nBỏ qua Nested CV theo cấu hình RUN_TRO_CV.")
        outer_splits = ()

    for outer_fold, (train_idx, test_idx) in enumerate(outer_splits, 1):
        print(f"\n" + "=" * 65)
        print(f"-> Đang chạy Outer Fold {outer_fold}/{OUTER_SPLITS}...")
        print("=" * 65)

        outer_train = data_filtered.iloc[train_idx].copy()
        outer_test = data_filtered.iloc[test_idx].copy()

        # Tính IQR độc lập trên outer_train để chống rò rỉ dữ liệu tuyệt đối
        fold_log_price_bounds = iqr_bounds(np.log(outer_train[TARGET]))
        fold_size_bounds = iqr_bounds(outer_train["size_m2"])

        outer_train_clean = apply_training_iqr(outer_train, fold_log_price_bounds, fold_size_bounds)
        outer_test_clean = apply_training_iqr(outer_test, fold_log_price_bounds, fold_size_bounds)

        # Khởi tạo Base Estimator và GridSearchCV (Inner Loop)
        base_estimator = make_lgbm_estimator()
        grid_search = GridSearchCV(
            estimator=base_estimator,
            param_grid=param_grid,
            cv=inner_cv,
            scoring=scoring_metrics,
            refit="r2",  # Chọn mô hình tốt nhất dựa theo R2
            n_jobs=-1,
        )

        # Fit GridSearchCV trên inner folds của outer training set
        grid_search.fit(outer_train_clean[FEATURES], outer_train_clean[TARGET])

        # --- IN KẾT QUẢ CHI TIẾT CỦA INNER CV (CẢ R2 VÀ MAE) ---
        print("   [Inner CV] Kết quả đánh giá các tổ hợp tham số:")
        cv_results = grid_search.cv_results_
        for mean_r2, std_r2, neg_mean_mae, std_mae, params in zip(
                cv_results["mean_test_r2"],
                cv_results["std_test_r2"],
                cv_results["mean_test_mae"],
                cv_results["std_test_mae"],
                cv_results["params"],
        ):
            mean_mae = -neg_mean_mae  # Đổi dấu từ neg_mean_absolute_error sang VND dương
            print(
                f"      R² = {mean_r2:.4f} (±{std_r2:.4f}) | "
                f"MAE = {mean_mae:,.0f} VND (±{std_mae:,.0f}) | Params: {params}"
            )

        best_model = grid_search.best_estimator_
        print(f"   => [Inner CV] Tham số tối ưu được chọn: {grid_search.best_params_}")

        # Đánh giá trên Outer Test Fold (dữ liệu chưa từng thấy)
        test_actual = outer_test_clean[TARGET].to_numpy(dtype=float)
        test_pred = best_model.predict(outer_test_clean[FEATURES])
        oof_actual.extend(test_actual.tolist())
        oof_pred.extend(test_pred.tolist())

        test_actual_log = np.log(test_actual)
        test_pred_log = np.log(test_pred)
        ape = np.abs(test_pred - test_actual) / test_actual

        r2_vnd = r2_score(test_actual, test_pred)
        r2_log = r2_score(test_actual_log, test_pred_log)
        mae = mean_absolute_error(test_actual, test_pred)
        rmse = np.sqrt(mean_squared_error(test_actual, test_pred))
        mape = ape.mean() * 100
        within_20pct = (ape <= 0.20).mean() * 100

        outer_results.append({
            "Outer_Fold": outer_fold,
            "Best_Params": str(grid_search.best_params_),
            "R2_VND": r2_vnd,
            "R2_Log": r2_log,
            "MAE_VND": mae,
            "RMSE_VND": rmse,
            "MAPE_pct": mape,
            "Within_20pct": within_20pct,
        })

        print(f"   [Outer Test] R²(VND): {r2_vnd:.4f} | MAE: {mae:,.0f} VND | MAPE: {mape:.2f}%")

    # 3. Tổng kết kết quả Nested CV
    summary_df = pd.DataFrame(outer_results)

    if not summary_df.empty:
        print("\n" + "=" * 65)
        print(f"--- KẾT QUẢ TỔNG KẾT NESTED CROSS-VALIDATION ({OUTER_SPLITS} FOLDS) ---")
        print("=" * 65)
        for col in ["R2_VND", "R2_Log", "MAE_VND", "RMSE_VND", "MAPE_pct", "Within_20pct"]:
            mean_val = summary_df[col].mean()
            std_val = summary_df[col].std(ddof=0)
            print(f"{col:15s} : Trung bình = {mean_val:10.4f}  |  Std = {std_val:10.4f}")
        print("=" * 65)

        summary_csv_path = MODELS_DIR / "lgbm_nested_cv_summary.csv"
        summary_df.to_csv(summary_csv_path, index=False)
        print(f"\nĐã lưu báo cáo chi tiết Nested CV tại: {summary_csv_path}")

    # 4. Huấn luyện mô hình Final trên toàn bộ dữ liệu sạch với GridSearch tối ưu toàn cục
    print("\nĐang huấn luyện mô hình Final hoàn chỉnh trên toàn bộ dữ liệu...")
    final_grid = GridSearchCV(
        estimator=make_lgbm_estimator(),
        param_grid=param_grid,
        cv=inner_cv,
        scoring=scoring_metrics,
        refit="r2",
        n_jobs=-1,
    )
    final_grid.fit(data_filtered[FEATURES], data_filtered[TARGET])

    joblib.dump(final_grid.best_estimator_, MODEL_PATH)

    holdout_test = None
    if oof_actual:
        oof_actual_array = np.asarray(oof_actual)
        oof_ape = np.abs(np.asarray(oof_pred) - oof_actual_array) / oof_actual_array
        holdout_test = {
            "median_ape": float(np.median(oof_ape)),
            "mape": float(oof_ape.mean()),
            "n_rows": len(oof_actual),
        }

    metadata = {
        "model": "LightGBMRegressor",
        "category": CATEGORY,
        "best_params": final_grid.best_params_,
        "cv_r2_vnd": float(final_grid.best_score_),
        "cv_r2_log": None,
        "nested_cv_r2_log": (
            float(summary_df["R2_Log"].mean()) if not summary_df.empty else None
        ),
        "holdout_test": holdout_test,
        "n_train_rows": int(len(data_filtered)),
        "input_columns": FEATURES,
        "furnishing_values": FURN_ORDER,
        "ward_values": sorted(clean_df["ward_name"].dropna().astype(str).unique().tolist()),
        "nearest_beach_code_values": sorted(
            clean_df["nearest_beach_code"].dropna().astype(str).unique().tolist()
        ),
        "nearest_uni_code_values": sorted(
            clean_df["nearest_uni_code"].dropna().astype(str).unique().tolist()
        ),
        "output": "Giá thuê dự đoán (VND/tháng)",
        "versions": {
            "sklearn": sklearn.__version__,
            "lightgbm": lightgbm.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
    }
    with META_PATH.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)

    print(f"Đã lưu mô hình tối ưu cuối cùng tại: {MODEL_PATH}")
    print(f"Đã lưu metadata cho backend tại: {META_PATH}")


if __name__ == "__main__":
    main()