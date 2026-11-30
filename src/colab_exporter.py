"""Helper to export Colab training artifacts into a lightweight Streamlit bundle.

Usage inside Google Colab (at the end of `train/train4.ipynb`):
    Run the exported cell added at the end of `train/train4.ipynb` or call
    `export_streamlit_bundle(...)` directly to generate `streamlit_bundle.zip`.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _to_builtin(obj: Any) -> Any:
    """Recursively convert NumPy/scalar objects to JSON-serializable Python types."""
    if isinstance(obj, dict):
        return {str(k): _to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_builtin(v) for v in obj]
    if isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    return obj


def export_streamlit_bundle(
    export_dir: str | Path = "artifacts_streamlit",
    zip_path: str | Path = "streamlit_bundle.zip",
    chrono_results: dict[str, dict[str, float]] | None = None,
    stratified_results: dict[str, dict[str, float]] | None = None,
    ensemble_weights: dict[str, float] | None = None,
    platt_params: dict[str, float] | None = None,
    thresholds: dict[str, float] | None = None,
    nn_histories: list[tuple[int, pd.DataFrame, int]] | None = None,
    chrono_test_arrays: dict[str, np.ndarray] | None = None,
    strat_test_arrays: dict[str, np.ndarray] | None = None,
    feature_names: list[str] | None = None,
    lgb_model: Any = None,
) -> Path:
    """Package metrics, epoch logs, test predictions, and feature importance into a zip."""
    out_dir = Path(export_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "source": "colab_export_v4",
        "chrono_results": _to_builtin(chrono_results or {}),
        "stratified_results": _to_builtin(stratified_results or {}),
        "ensemble_weights": _to_builtin(ensemble_weights or {}),
        "platt_params": _to_builtin(platt_params or {}),
        "thresholds": _to_builtin(thresholds or {}),
    }
    (out_dir / "metrics_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    if nn_histories:
        frames = []
        for seed, hist_df, best_ep in nn_histories:
            df = hist_df.copy()
            df["experiment"] = "train4 SlimTabularResNet"
            df["seed"] = int(seed)
            df["best_epoch"] = int(best_ep)
            frames.append(df)
        pd.concat(frames, ignore_index=True).to_csv(
            out_dir / "training_history.csv",
            index=False,
        )

    if chrono_test_arrays:
        np.savez_compressed(
            out_dir / "test_eval_predictions.npz",
            **{k: np.asarray(v) for k, v in chrono_test_arrays.items()},
        )

    if strat_test_arrays:
        np.savez_compressed(
            out_dir / "stratified_eval_predictions.npz",
            **{k: np.asarray(v) for k, v in strat_test_arrays.items()},
        )

    if lgb_model is not None and feature_names is not None:
        booster = getattr(lgb_model, "booster_", None)
        if booster is not None:
            fi_df = pd.DataFrame({
                "feature": list(feature_names),
                "importance_gain": booster.feature_importance(importance_type="gain"),
                "importance_split": booster.feature_importance(importance_type="split"),
            }).sort_values("importance_gain", ascending=False)
            fi_df.to_csv(out_dir / "feature_importance.csv", index=False)

    bundle = Path(zip_path)
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(out_dir.glob("*")):
            if file_path.is_file():
                zf.write(file_path, arcname=f"artifacts_streamlit/{file_path.name}")
    return bundle
