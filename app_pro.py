import io
from pathlib import Path
from typing import Dict, Tuple, Optional, List

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.ensemble import RandomForestRegressor

import joblib

# Optional deps (required by requirements.txt)
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor


# =========================
# Core utility functions
# =========================
def load_data(
    default_dir: Path,
    train_uploader,
    val_uploader,
    test_uploader,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load train/val/test CSV from:
    - Uploaded files if provided
    - Else default_dir / data_*.csv
    """
    def _read_csv(uploaded, fallback_path: Path) -> pd.DataFrame:
        if uploaded is not None:
            return pd.read_csv(uploaded)
        if fallback_path.exists():
            return pd.read_csv(fallback_path)
        raise FileNotFoundError(f"Không tìm thấy file: {fallback_path.name} (và cũng chưa upload).")

    train_path = default_dir / "data_train.csv"
    val_path = default_dir / "data_validation.csv"
    test_path = default_dir / "data_test.csv"

    df_train = _read_csv(train_uploader, train_path)
    df_val = _read_csv(val_uploader, val_path)
    df_test = _read_csv(test_uploader, test_path)

    return df_train, df_val, df_test


def align_columns(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    target_col: str = "price_base",
    drop_cols: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str]]:
    """
    - Drop target + id cols (title) from features
    - Take intersection columns across train/val/test to avoid schema mismatch (test may have extra cols)
    - Return aligned feature DataFrames + feature_cols list (original feature space, before one-hot)
    """
    drop_cols = drop_cols or []
    must_drop = set(drop_cols + [target_col])

    for name, df in [("train", df_train), ("validation", df_val), ("test", df_test)]:
        if target_col not in df.columns:
            raise ValueError(f"Tập {name} thiếu cột target '{target_col}'.")

    # feature candidates per split
    f_train = [c for c in df_train.columns if c not in must_drop]
    f_val = [c for c in df_val.columns if c not in must_drop]
    f_test = [c for c in df_test.columns if c not in must_drop]

    # intersection (ordered by train columns for stability)
    inter = [c for c in f_train if (c in f_val) and (c in f_test)]

    if len(inter) == 0:
        raise ValueError("Không có cột feature chung giữa train/validation/test sau khi loại bỏ target/drop_cols.")

    X_train = df_train[inter].copy()
    X_val = df_val[inter].copy()
    X_test = df_test[inter].copy()

    return X_train, X_val, X_test, inter


def build_model(model_name: str, params: Dict) -> object:
    """
    Return a regressor instance based on model_name and params.
    """
    if model_name == "RandomForestRegressor":
        return RandomForestRegressor(
            n_estimators=int(params.get("n_estimators", 500)),
            max_depth=None if params.get("max_depth", 0) == 0 else int(params["max_depth"]),
            min_samples_split=int(params.get("min_samples_split", 2)),
            min_samples_leaf=int(params.get("min_samples_leaf", 1)),
            max_features=params.get("max_features", "auto"),
            n_jobs=-1,
            random_state=int(params.get("random_state", 42)),
        )

    if model_name == "XGBoostRegressor":
        return XGBRegressor(
            n_estimators=int(params.get("n_estimators", 1500)),
            max_depth=int(params.get("max_depth", 8)),
            learning_rate=float(params.get("learning_rate", 0.03)),
            subsample=float(params.get("subsample", 0.9)),
            colsample_bytree=float(params.get("colsample_bytree", 0.9)),
            reg_alpha=float(params.get("reg_alpha", 0.0)),
            reg_lambda=float(params.get("reg_lambda", 1.0)),
            objective="reg:squarederror",
            n_jobs=-1,
            random_state=int(params.get("random_state", 42)),
        )

    if model_name == "LightGBMRegressor":
        return LGBMRegressor(
            n_estimators=int(params.get("n_estimators", 3000)),
            num_leaves=int(params.get("num_leaves", 63)),
            max_depth=-1 if params.get("max_depth", 0) == 0 else int(params["max_depth"]),
            learning_rate=float(params.get("learning_rate", 0.03)),
            subsample=float(params.get("subsample", 0.9)),
            colsample_bytree=float(params.get("colsample_bytree", 0.9)),
            reg_alpha=float(params.get("reg_alpha", 0.0)),
            reg_lambda=float(params.get("reg_lambda", 0.0)),
            random_state=int(params.get("random_state", 42)),
        )

    raise ValueError(f"Unsupported model_name: {model_name}")


def _safe_mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    """
    Safe MAPE: avoid division by 0 or tiny values.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.maximum(np.abs(y_true), eps)
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)


def _accuracy_within_pct(y_true: np.ndarray, y_pred: np.ndarray, pct: float = 0.10, eps: float = 1e-8) -> float:
    """
    Accuracy (regression): % predictions within ±pct of true value.
    Use safe denominator to handle tiny y_true.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.maximum(np.abs(y_true), eps)
    rel_err = np.abs(y_pred - y_true) / denom
    return float(np.mean(rel_err <= pct) * 100.0)


def train_and_eval(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    model_name: str,
    model_params: Dict,
) -> Tuple[Pipeline, Dict, np.ndarray]:
    """
    Build sklearn Pipeline: preprocess (impute/onehot) + model
    Fit on train only (no leakage), eval on validation.
    Return fitted pipeline, metrics dict, y_pred_val.
    """
    # Detect dtypes on training columns (robust)
    num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X_train.columns if c not in num_cols]

    numeric_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
    ])

    categorical_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", __import__("sklearn").preprocessing.OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, num_cols),
            ("cat", categorical_pipe, cat_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    model = build_model(model_name, model_params)

    pipe = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("model", model),
    ])

    pipe.fit(X_train, y_train)

    y_pred_val = pipe.predict(X_val)

    metrics = compute_metrics(y_val.values, y_pred_val)

    return pipe, metrics, y_pred_val


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": rmse,
        "MAPE(%)": _safe_mape(y_true, y_pred),
        "Accuracy@±10%(%)": _accuracy_within_pct(y_true, y_pred, pct=0.10),
    }


def predict_single(
    pipe: Pipeline,
    X_row: pd.DataFrame,
    expected_feature_cols: List[str],
) -> float:
    """
    Align one-row dataframe to expected feature columns:
    - drop extra
    - add missing with NaN
    Then pipe predicts (imputer fills NaN using train-fitted statistics).
    """
    x = X_row.copy()

    # Drop extras
    x = x[[c for c in x.columns if c in expected_feature_cols]].copy()

    # Add missing
    for c in expected_feature_cols:
        if c not in x.columns:
            x[c] = np.nan

    x = x[expected_feature_cols]
    pred = pipe.predict(x)[0]
    return float(pred)


def dataframe_profile(df: pd.DataFrame) -> Tuple[int, int, pd.Series]:
    return df.shape[0], df.shape[1], df.isna().sum().sort_values(ascending=False)


def plot_scatter_ytrue_ypred(y_true: np.ndarray, y_pred: np.ndarray, title: str):
    fig = plt.figure()
    plt.scatter(y_true, y_pred, alpha=0.6)
    mn = float(min(np.min(y_true), np.min(y_pred)))
    mx = float(max(np.max(y_true), np.max(y_pred)))
    plt.plot([mn, mx], [mn, mx])
    plt.xlabel("y_true")
    plt.ylabel("y_pred")
    plt.title(title)
    st.pyplot(fig)


def plot_residual_hist(y_true: np.ndarray, y_pred: np.ndarray, title: str):
    resid = y_pred - y_true
    fig = plt.figure()
    plt.hist(resid, bins=40)
    plt.xlabel("Residual (y_pred - y_true)")
    plt.ylabel("Count")
    plt.title(title)
    st.pyplot(fig)


def plot_feature_importance(pipe: Pipeline, top_k: int = 30):
    """
    Support feature importance for RF/XGB/LGBM via .feature_importances_ if available.
    Works with preprocessing one-hot: use get_feature_names_out().
    """
    model = pipe.named_steps["model"]
    preprocess = pipe.named_steps["preprocess"]

    if not hasattr(model, "feature_importances_"):
        st.info("Model không hỗ trợ feature_importances_.")
        return

    try:
        feat_names = preprocess.get_feature_names_out()
    except Exception:
        feat_names = None

    importances = getattr(model, "feature_importances_")
    importances = np.asarray(importances, dtype=float)

    if feat_names is None or len(feat_names) != len(importances):
        # fallback to indices
        feat_names = np.array([f"f{i}" for i in range(len(importances))])

    idx = np.argsort(importances)[::-1][:top_k]
    top_names = np.array(feat_names)[idx]
    top_vals = importances[idx]

    fig = plt.figure()
    plt.barh(range(len(top_vals))[::-1], top_vals[::-1])
    plt.yticks(range(len(top_vals))[::-1], top_names[::-1])
    plt.xlabel("Importance")
    plt.title(f"Top {top_k} Feature Importances")
    plt.tight_layout()
    st.pyplot(fig)


# =========================
# Streamlit UI
# =========================
st.set_page_config(page_title="Laptop Price Trainer", layout="wide")
st.title("🧠 Laptop Price Prediction Trainer (Train/Val/Test)")

default_dir = Path(__file__).parent

with st.sidebar:
    st.header("Data Input")
    train_up = st.file_uploader("Upload data_train.csv", type=["csv"], key="train_uploader")
    val_up = st.file_uploader("Upload data_validation.csv", type=["csv"], key="val_uploader")
    test_up = st.file_uploader("Upload data_test.csv", type=["csv"], key="test_uploader")

    st.divider()
    st.header("Model")
    model_name = st.selectbox(
        "Chọn model",
        ["RandomForestRegressor", "XGBoostRegressor", "LightGBMRegressor"],
        index=0,
    )

    st.subheader("Hyperparameters")
    common_random_state = st.number_input("random_state", min_value=0, max_value=10_000, value=42, step=1)

    params = {"random_state": int(common_random_state)}

    if model_name == "RandomForestRegressor":
        params["n_estimators"] = st.slider("n_estimators", 100, 3000, 800, 50)
        params["max_depth"] = st.slider("max_depth (0 = None)", 0, 80, 0, 1)
        params["min_samples_split"] = st.slider("min_samples_split", 2, 20, 2, 1)
        params["min_samples_leaf"] = st.slider("min_samples_leaf", 1, 20, 1, 1)
        params["max_features"] = st.selectbox("max_features", ["auto", "sqrt", "log2"], index=1)

    elif model_name == "XGBoostRegressor":
        params["n_estimators"] = st.slider("n_estimators", 200, 6000, 2000, 100)
        params["max_depth"] = st.slider("max_depth", 2, 16, 8, 1)
        params["learning_rate"] = st.number_input("learning_rate", min_value=0.001, max_value=0.5, value=0.03, step=0.005)
        params["subsample"] = st.slider("subsample", 0.3, 1.0, 0.9, 0.05)
        params["colsample_bytree"] = st.slider("colsample_bytree", 0.3, 1.0, 0.9, 0.05)
        params["reg_alpha"] = st.number_input("reg_alpha", min_value=0.0, max_value=50.0, value=0.0, step=0.5)
        params["reg_lambda"] = st.number_input("reg_lambda", min_value=0.0, max_value=50.0, value=1.0, step=0.5)

    else:  # LightGBMRegressor
        params["n_estimators"] = st.slider("n_estimators", 200, 10000, 3000, 200)
        params["num_leaves"] = st.slider("num_leaves", 15, 255, 63, 2)
        params["max_depth"] = st.slider("max_depth (0 = -1/unlimited)", 0, 64, 0, 1)
        params["learning_rate"] = st.number_input("learning_rate", min_value=0.001, max_value=0.5, value=0.03, step=0.005)
        params["subsample"] = st.slider("subsample", 0.3, 1.0, 0.9, 0.05)
        params["colsample_bytree"] = st.slider("colsample_bytree", 0.3, 1.0, 0.9, 0.05)
        params["reg_alpha"] = st.number_input("reg_alpha", min_value=0.0, max_value=50.0, value=0.0, step=0.5)
        params["reg_lambda"] = st.number_input("reg_lambda", min_value=0.0, max_value=50.0, value=0.0, step=0.5)

    st.divider()
    train_btn = st.button("🚀 Train", type="primary")
    eval_test_btn = st.button("🧪 Evaluate on Test")


# -------------------------
# Load data (cached)
# -------------------------
@st.cache_data(show_spinner=False)
def _cached_load_data(default_dir_: str, train_bytes, val_bytes, test_bytes):
    # Use bytes to enable caching even when uploaded file changes
    def _to_buf(b):
        return io.BytesIO(b) if b is not None else None

    train_buf = _to_buf(train_bytes)
    val_buf = _to_buf(val_bytes)
    test_buf = _to_buf(test_bytes)

    return load_data(Path(default_dir_), train_buf, val_buf, test_buf)


def _get_upload_bytes(uploader) -> Optional[bytes]:
    if uploader is None:
        return None
    return uploader.getvalue()


try:
    df_train, df_val, df_test = _cached_load_data(
        str(default_dir),
        _get_upload_bytes(train_up),
        _get_upload_bytes(val_up),
        _get_upload_bytes(test_up),
    )
except Exception as e:
    st.error(str(e))
    st.stop()

TARGET = "price_base"
DROP_COLS = ["title"]

# -------------------------
# Data Overview
# -------------------------
st.subheader("1) Data Overview")

c1, c2, c3 = st.columns(3)
with c1:
    st.markdown("### Train")
    st.dataframe(df_train.head(10), use_container_width=True)
    r, c, nan = dataframe_profile(df_train)
    st.write(f"- Shape: **{r} x {c}**")
    st.write("- Top NaN columns:")
    st.dataframe(nan.head(10).rename("NaN_count"), use_container_width=True)

with c2:
    st.markdown("### Validation")
    st.dataframe(df_val.head(10), use_container_width=True)
    r, c, nan = dataframe_profile(df_val)
    st.write(f"- Shape: **{r} x {c}**")
    st.write("- Top NaN columns:")
    st.dataframe(nan.head(10).rename("NaN_count"), use_container_width=True)

with c3:
    st.markdown("### Test")
    st.dataframe(df_test.head(10), use_container_width=True)
    r, c, nan = dataframe_profile(df_test)
    st.write(f"- Shape: **{r} x {c}**")
    st.write("- Top NaN columns:")
    st.dataframe(nan.head(10).rename("NaN_count"), use_container_width=True)

# -------------------------
# Align columns (no leakage)
# -------------------------
try:
    X_train, X_val, X_test, feature_cols = align_columns(
        df_train, df_val, df_test, target_col=TARGET, drop_cols=DROP_COLS
    )
    y_train = df_train[TARGET].copy()
    y_val = df_val[TARGET].copy()
    y_test = df_test[TARGET].copy()
except Exception as e:
    st.error(str(e))
    st.stop()

st.info(
    f"Đã lấy **intersection features** để tránh lệch schema: "
    f"**{len(feature_cols)}** cột chung (đã loại '{TARGET}' và {DROP_COLS})."
)

# Session state
if "pipe" not in st.session_state:
    st.session_state.pipe = None
if "feature_cols" not in st.session_state:
    st.session_state.feature_cols = feature_cols
if "val_pred" not in st.session_state:
    st.session_state.val_pred = None
if "val_metrics" not in st.session_state:
    st.session_state.val_metrics = None
if "test_metrics" not in st.session_state:
    st.session_state.test_metrics = None
if "test_pred_df" not in st.session_state:
    st.session_state.test_pred_df = None


# -------------------------
# Train
# -------------------------
st.subheader("2) Train & Evaluate")

if train_btn:
    with st.spinner("Training..."):
        pipe, val_metrics, y_pred_val = train_and_eval(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            model_name=model_name,
            model_params=params,
        )
    st.session_state.pipe = pipe
    st.session_state.feature_cols = feature_cols
    st.session_state.val_pred = y_pred_val
    st.session_state.val_metrics = val_metrics
    st.session_state.test_metrics = None
    st.session_state.test_pred_df = None

if st.session_state.pipe is None:
    st.warning("Hãy bấm **Train** để huấn luyện mô hình.")
else:
    st.success("Đã train xong. Đang hiển thị kết quả Validation.")

    # Metrics (validation)
    st.markdown("### Validation Metrics")
    st.json(st.session_state.val_metrics)

    # Plots (validation)
    st.markdown("### Validation Plots")
    y_pred_val = st.session_state.val_pred
    plot_scatter_ytrue_ypred(y_val.values, y_pred_val, "Validation: y_true vs y_pred")
    plot_residual_hist(y_val.values, y_pred_val, "Validation: Residual Histogram")

    st.markdown("### Feature Importance")
    plot_feature_importance(st.session_state.pipe, top_k=30)

    # Evaluate test on demand
    if eval_test_btn:
        with st.spinner("Evaluating on test..."):
            y_pred_test = st.session_state.pipe.predict(X_test)
            test_metrics = compute_metrics(y_test.values, y_pred_test)

            # Build prediction export df
            out = df_test.copy()
            out["y_pred_price_base"] = y_pred_test
            st.session_state.test_metrics = test_metrics
            st.session_state.test_pred_df = out

    if st.session_state.test_metrics is not None:
        st.markdown("### Test Metrics")
        st.json(st.session_state.test_metrics)


# -------------------------
# Predict
# -------------------------
st.subheader("3) Predict")

if st.session_state.pipe is None:
    st.info("Bạn cần train model trước khi Predict.")
else:
    tabs = st.tabs(["Cách 1: Nhập tay", "Cách 2: Upload 1 dòng CSV"])

    expected_cols = st.session_state.feature_cols

    with tabs[0]:
        st.write("Form sẽ sinh theo **feature columns (intersection)** sau khi load data.")
        with st.form("manual_predict_form"):
            # Split to columns for nicer UI
            ncols = 3
            cols = st.columns(ncols)
            inputs = {}

            for i, col in enumerate(expected_cols):
                # Decide widget type by train dtype
                dtype = X_train[col].dtype
                with cols[i % ncols]:
                    if np.issubdtype(dtype, np.number):
                        # allow NaN via empty -> use None then convert to NaN
                        val = st.number_input(f"{col}", value=None, step=1.0, format="%f")
                        inputs[col] = (np.nan if val is None else float(val))
                    else:
                        txt = st.text_input(f"{col}", value="")
                        inputs[col] = (np.nan if txt.strip() == "" else txt)

            submitted = st.form_submit_button("Predict")

        if submitted:
            row_df = pd.DataFrame([inputs])
            pred = predict_single(st.session_state.pipe, row_df, expected_cols)
            st.metric("Predicted price_base", f"{pred:,.0f}")

    with tabs[1]:
        up_one = st.file_uploader("Upload CSV (1 dòng)", type=["csv"], key="single_row_csv")
        if up_one is not None:
            df_one = pd.read_csv(up_one)
            if len(df_one) != 1:
                st.error("File CSV phải chứa đúng **1 dòng** dữ liệu.")
            else:
                pred = predict_single(st.session_state.pipe, df_one, expected_cols)
                st.metric("Predicted price_base", f"{pred:,.0f}")


# -------------------------
# Export
# -------------------------
st.subheader("4) Export")

if st.session_state.pipe is None:
    st.info("Bạn cần train model trước khi Export.")
else:
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("### Export model.joblib")
        buf = io.BytesIO()
        joblib.dump(st.session_state.pipe, buf)
        st.download_button(
            label="⬇️ Download model.joblib",
            data=buf.getvalue(),
            file_name="model.joblib",
            mime="application/octet-stream",
        )

    with c2:
        st.markdown("### Export test_predictions.csv")
        if st.session_state.test_pred_df is None:
            st.info("Bấm **Evaluate on Test** để tạo dự đoán cho toàn bộ test set trước.")
        else:
            csv_bytes = st.session_state.test_pred_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Download test_predictions.csv",
                data=csv_bytes,
                file_name="test_predictions.csv",
                mime="text/csv",
            )
