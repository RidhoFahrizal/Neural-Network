"""Data and artifact loaders for the Hotel Booking ML Analytics Streamlit dashboard."""

from __future__ import annotations

import json
import zipfile
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

ARTIFACTS_DIR = Path("artifacts_streamlit")
DATASET_PATH = Path("hotel_bookings.csv")

MONTH_MAP = {
    "January": 1, "February": 2, "March": 3, "April": 4,
    "May": 5, "June": 6, "July": 7, "August": 8,
    "September": 9, "October": 10, "November": 11, "December": 12,
}


def get_artifact_status() -> dict[str, bool]:
    """Return availability flags for each expected Streamlit artifact file."""
    return {
        "metrics_summary": (ARTIFACTS_DIR / "metrics_summary.json").exists(),
        "training_history": (ARTIFACTS_DIR / "training_history.csv").exists(),
        "chrono_predictions": (ARTIFACTS_DIR / "test_eval_predictions.npz").exists(),
        "stratified_predictions": (ARTIFACTS_DIR / "stratified_eval_predictions.npz").exists(),
        "feature_importance": (ARTIFACTS_DIR / "feature_importance.csv").exists(),
        "raw_dataset": DATASET_PATH.exists(),
    }


def extract_uploaded_bundle(zip_bytes: bytes) -> list[str]:
    """Extract `streamlit_bundle.zip` into `artifacts_streamlit/` safely."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    extracted: list[str] = []
    allowed_names = {
        "metrics_summary.json",
        "training_history.csv",
        "test_eval_predictions.npz",
        "stratified_eval_predictions.npz",
        "feature_importance.csv",
    }
    with zipfile.ZipFile(BytesIO(zip_bytes), "r") as zf:
        for member in zf.namelist():
            name = Path(member).name
            if name in allowed_names and not member.endswith("/"):
                target = ARTIFACTS_DIR / name
                target.write_bytes(zf.read(member))
                extracted.append(name)
    st.cache_data.clear()
    return extracted


@st.cache_data(show_spinner=False)
def load_metrics_summary() -> dict[str, Any]:
    """Load model benchmark tables and calibration parameters."""
    path = ARTIFACTS_DIR / "metrics_summary.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_training_history() -> pd.DataFrame:
    """Load epoch-level training history DataFrame."""
    path = ARTIFACTS_DIR / "training_history.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_eval_predictions(split_mode: str = "Chronological") -> dict[str, np.ndarray]:
    """Load ground truth and predicted probability arrays for interactive curves."""
    filename = (
        "test_eval_predictions.npz"
        if split_mode == "Chronological"
        else "stratified_eval_predictions.npz"
    )
    path = ARTIFACTS_DIR / filename
    if not path.exists():
        return {}
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


@st.cache_data(show_spinner=False)
def load_feature_importance() -> pd.DataFrame:
    """Load feature importance rankings exported from LightGBM."""
    path = ARTIFACTS_DIR / "feature_importance.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data(show_spinner="Memuat dan membersihkan ringkasan EDA hotel_bookings.csv...")
def load_eda_aggregates() -> dict[str, Any]:
    """Compute cleaned dataset aggregates matching the project cleaning rules."""
    if not DATASET_PATH.exists():
        return {}

    raw = pd.read_csv(DATASET_PATH)
    df = raw.drop_duplicates(subset=list(raw.columns)).copy()
    df["children"] = df["children"].fillna(0)
    df["meal"] = df["meal"].replace("Undefined", "SC")
    df = df[~df["market_segment"].isin(["Undefined"])]
    df = df[~df["distribution_channel"].isin(["Undefined"])]
    total_guests = df["adults"] + df["children"] + df["babies"]
    df = df[(total_guests > 0) & (df["adr"] >= 0) & (df["adr"] < 1000)].copy()
    df["arrival_date_month_num"] = df["arrival_date_month"].map(MONTH_MAP)
    df["year_month"] = (
        df["arrival_date_year"].astype(str)
        + "-"
        + df["arrival_date_month_num"].astype(str).str.zfill(2)
    )

    yoy = (
        df.groupby("arrival_date_year")["is_canceled"]
        .agg(bookings="count", cancel_rate="mean")
        .reset_index()
    )
    monthly = (
        df.groupby("year_month")["is_canceled"]
        .agg(bookings="count", cancel_rate="mean")
        .reset_index()
        .sort_values("year_month")
    )
    by_hotel = (
        df.groupby("hotel")["is_canceled"]
        .agg(bookings="count", cancel_rate="mean", avg_adr=lambda s: df.loc[s.index, "adr"].mean())
        .reset_index()
    )
    by_deposit = (
        df.groupby("deposit_type")["is_canceled"]
        .agg(bookings="count", cancel_rate="mean")
        .reset_index()
        .sort_values("cancel_rate", ascending=False)
    )
    by_segment = (
        df.groupby("market_segment")["is_canceled"]
        .agg(bookings="count", cancel_rate="mean")
        .reset_index()
        .sort_values("cancel_rate", ascending=False)
    )
    lead_bins = pd.cut(
        df["lead_time"],
        bins=[-1, 7, 30, 90, 180, 365, 1000],
        labels=["0-7d", "8-30d", "31-90d", "91-180d", "181-365d", ">365d"],
    )
    by_lead = (
        df.assign(lead_bucket=lead_bins)
        .groupby("lead_bucket", observed=False)["is_canceled"]
        .agg(bookings="count", cancel_rate="mean")
        .reset_index()
    )

    return {
        "raw_rows": int(len(raw)),
        "cleaned_rows": int(len(df)),
        "overall_cancel_rate": float(df["is_canceled"].mean()),
        "yoy": yoy,
        "monthly": monthly,
        "by_hotel": by_hotel,
        "by_deposit": by_deposit,
        "by_segment": by_segment,
        "by_lead": by_lead,
    }
