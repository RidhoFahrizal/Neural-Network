"""Interactive Plotly chart builders for ML evaluation & hotel booking analytics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

PALETTE = [
    "#3B82F6",  # Blue
    "#10B981",  # Emerald
    "#F59E0B",  # Amber
    "#EC4899",  # Pink
    "#8B5CF6",  # Violet
    "#06B6D4",  # Cyan
    "#F97316",  # Orange
    "#94A3B8",  # Slate
]


def _apply_layout(fig: go.Figure, title: str, height: int = 420) -> go.Figure:
    """Apply consistent transparent dark styling across Plotly figures."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17,24,39,0.45)",
        height=height,
        margin=dict(l=40, r=25, t=55, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def plot_model_comparison_bar(bench_df: pd.DataFrame, metric: str) -> go.Figure:
    """Create horizontal bar chart comparing models on the selected metric."""
    ascending = metric == "Brier Score"
    ordered = bench_df.sort_values(metric, ascending=not ascending).copy()
    ordered["Model"] = ordered.index

    fig = px.bar(
        ordered,
        x=metric,
        y="Model",
        orientation="h",
        text=ordered[metric].map(lambda v: f"{v:.4f}"),
        color=metric,
        color_continuous_scale="Blues_r" if ascending else "Blues",
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_coloraxes(showscale=False)
    x_min = max(0.0, float(ordered[metric].min()) * 0.85)
    x_max = float(ordered[metric].max()) * 1.08
    fig.update_xaxes(range=[x_min, min(1.02, x_max) if metric != "Brier Score" else x_max])
    direction_note = "(Lebih Kecil Lebih Baik)" if ascending else "(Lebih Tinggi Lebih Baik)"
    return _apply_layout(fig, f"Perbandingan Model — {metric} {direction_note}", height=430)


def plot_drift_comparison(chrono_df: pd.DataFrame, strat_df: pd.DataFrame) -> go.Figure:
    """Compare Chronological (Drift) vs Stratified benchmark metrics side-by-side."""
    metrics = ["Accuracy", "ROC-AUC", "PR-AUC", "F1", "Brier Score"]
    chrono_best = chrono_df.loc[chrono_df["ROC-AUC"].idxmax(), metrics]
    strat_best = strat_df.loc[strat_df["ROC-AUC"].idxmax(), metrics]

    comp = pd.DataFrame({
        "Metric": metrics * 2,
        "Score": list(chrono_best.values) + list(strat_best.values),
        "Split": ["Chronological (Drift Jun–Aug 2017)"] * len(metrics)
        + ["Stratified (Full 2015–2017)"] * len(metrics),
    })

    fig = px.bar(
        comp,
        x="Metric",
        y="Score",
        color="Split",
        barmode="group",
        text=comp["Score"].map(lambda v: f"{v:.3f}"),
        color_discrete_sequence=["#F59E0B", "#3B82F6"],
    )
    fig.update_traces(textposition="outside")
    fig.update_yaxes(range=[0, 1.05])
    return _apply_layout(fig, "Dampak Concept Drift: Chronological vs Stratified Hold-Out", height=400)


def plot_training_curves(hist_df: pd.DataFrame, experiment_filter: str) -> go.Figure:
    """Plot Loss and ROC-AUC curves across epochs with best-epoch markers."""
    sub = hist_df[hist_df["experiment"] == experiment_filter].copy()
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Loss Curve (Train vs Validation)", "Validation ROC-AUC & Brier Score"),
    )

    has_seeds = "seed" in sub.columns and sub["seed"].nunique() > 1
    groups = sub.groupby("seed") if has_seeds else [(None, sub)]

    for idx, (seed_val, grp) in enumerate(groups):
        color = PALETTE[idx % len(PALETTE)]
        label_prefix = f"Seed {seed_val} " if seed_val is not None else ""
        grp = grp.sort_values("epoch")

        fig.add_trace(
            go.Scatter(
                x=grp["epoch"], y=grp["train_loss"],
                mode="lines", name=f"{label_prefix}Train Loss",
                line=dict(color=color, dash="dot", width=2),
            ),
            row=1, col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=grp["epoch"], y=grp["val_loss"],
                mode="lines+markers", name=f"{label_prefix}Val Loss",
                line=dict(color=color, width=2.5), marker=dict(size=5),
            ),
            row=1, col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=grp["epoch"], y=grp["val_auc"],
                mode="lines+markers", name=f"{label_prefix}Val AUC",
                line=dict(color=color, width=2.5), marker=dict(size=5),
            ),
            row=1, col=2,
        )
        if "val_brier" in grp.columns and grp["val_brier"].notna().any():
            fig.add_trace(
                go.Scatter(
                    x=grp["epoch"], y=grp["val_brier"],
                    mode="lines", name=f"{label_prefix}Val Brier",
                    line=dict(color="#94A3B8", dash="dash", width=1.8),
                ),
                row=1, col=2,
            )

        if "best_epoch" in grp.columns and grp["best_epoch"].notna().any():
            bep = int(grp["best_epoch"].iloc[0])
            fig.add_vline(
                x=bep, line_width=1.3, line_dash="dash", line_color="#10B981",
                annotation_text=f"Best@{bep}", row=1, col=1,
            )

    fig.update_xaxes(title_text="Epoch", row=1, col=1)
    fig.update_xaxes(title_text="Epoch", row=1, col=2)
    fig.update_yaxes(title_text="BCE Loss", row=1, col=1)
    fig.update_yaxes(title_text="Score", row=1, col=2)
    return _apply_layout(fig, f"Diagnostik Pelatihan — {experiment_filter}", height=440)


def plot_roc_and_pr_curves(y_true: np.ndarray, probs_dict: dict[str, np.ndarray]) -> go.Figure:
    """Plot overlaid ROC and Precision-Recall curves for selected models."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("ROC Curve", "Precision-Recall Curve"),
    )

    prevalence = float(np.mean(y_true))
    fig.add_trace(
        go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines", name="Random (0.500)",
            line=dict(color="#64748B", dash="dash", width=1.2),
            showlegend=False,
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1], y=[prevalence, prevalence], mode="lines",
            name=f"Baseline ({prevalence:.3f})",
            line=dict(color="#64748B", dash="dash", width=1.2),
            showlegend=False,
        ),
        row=1, col=2,
    )

    for idx, (name, probs) in enumerate(probs_dict.items()):
        color = PALETTE[idx % len(PALETTE)]
        fpr, tpr, _ = roc_curve(y_true, probs)
        roc_val = roc_auc_score(y_true, probs)
        prec, rec, _ = precision_recall_curve(y_true, probs)
        pr_val = average_precision_score(y_true, probs)

        fig.add_trace(
            go.Scatter(
                x=fpr, y=tpr, mode="lines",
                name=f"{name} (AUC={roc_val:.3f} | PR={pr_val:.3f})",
                line=dict(color=color, width=2.4),
            ),
            row=1, col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=rec, y=prec, mode="lines",
                name=name,
                line=dict(color=color, width=2.4),
                showlegend=False,
            ),
            row=1, col=2,
        )

    fig.update_xaxes(title_text="False Positive Rate", row=1, col=1)
    fig.update_yaxes(title_text="True Positive Rate", row=1, col=1)
    fig.update_xaxes(title_text="Recall", row=1, col=2)
    fig.update_yaxes(title_text="Precision", row=1, col=2)
    return _apply_layout(fig, "Kurva ROC-AUC & Precision-Recall", height=440)


def plot_calibration_curve(y_true: np.ndarray, probs_dict: dict[str, np.ndarray], n_bins: int = 10) -> go.Figure:
    """Plot Reliability Diagram comparing predicted probabilities against empirical frequency."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines",
            name="Kalibrasi Sempurna",
            line=dict(color="#94A3B8", dash="dash", width=1.5),
        )
    )

    for idx, (name, probs) in enumerate(probs_dict.items()):
        prob_true, prob_pred = calibration_curve(y_true, probs, n_bins=n_bins, strategy="uniform")
        brier = brier_score_loss(y_true, probs)
        fig.add_trace(
            go.Scatter(
                x=prob_pred, y=prob_true,
                mode="lines+markers",
                name=f"{name} (Brier={brier:.4f})",
                line=dict(color=PALETTE[idx % len(PALETTE)], width=2.5),
                marker=dict(size=7),
            )
        )

    fig.update_xaxes(title_text="Mean Predicted Probability", range=[0, 1])
    fig.update_yaxes(title_text="Fraction of Positives (Actual Cancel)", range=[0, 1])
    return _apply_layout(fig, "Reliability Diagram (Kalibrasi Probabilitas)", height=420)


def compute_threshold_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, float | int]:
    """Compute scalar metrics and confusion counts for a given threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def plot_confusion_matrix_from_counts(tn: int, fp: int, fn: int, tp: int, threshold: float) -> go.Figure:
    """Render annotated Confusion Matrix heatmap from TN/FP/FN/TP counts."""
    z = [[tn, fp], [fn, tp]]
    total = tn + fp + fn + tp
    labels = [
        [f"TN: {tn:,}<br>({tn / total:.1%})", f"FP (Overbook Risk): {fp:,}<br>({fp / total:.1%})"],
        [f"FN (Empty Room): {fn:,}<br>({fn / total:.1%})", f"TP: {tp:,}<br>({tp / total:.1%})"],
    ]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Pred: Arrive (0)", "Pred: Cancel (1)"],
            y=["Actual: Arrive (0)", "Actual: Cancel (1)"],
            text=labels,
            texttemplate="%{text}",
            textfont=dict(size=14),
            colorscale="Blues",
            showscale=False,
        )
    )
    fig.update_yaxes(autorange="reversed")
    return _apply_layout(fig, f"Confusion Matrix (Threshold = {threshold:.2f})", height=380)


def plot_threshold_tradeoff(y_true: np.ndarray, y_prob: np.ndarray) -> go.Figure:
    """Plot Accuracy, F1, Precision, and Recall across thresholds 0.10..0.90."""
    thresholds = np.linspace(0.10, 0.90, 41)
    records = []
    for thr in thresholds:
        m = compute_threshold_metrics(y_true, y_prob, float(thr))
        records.append({
            "Threshold": float(thr),
            "Accuracy": m["accuracy"],
            "F1": m["f1"],
            "Precision": m["precision"],
            "Recall": m["recall"],
        })
    df = pd.DataFrame(records)
    fig = go.Figure()
    for idx, col in enumerate(["Accuracy", "F1", "Precision", "Recall"]):
        fig.add_trace(
            go.Scatter(
                x=df["Threshold"], y=df[col], mode="lines",
                name=col, line=dict(color=PALETTE[idx], width=2.4),
            )
        )
    fig.update_xaxes(title_text="Decision Threshold")
    fig.update_yaxes(title_text="Score", range=[0, 1.02])
    return _apply_layout(fig, "Trade-Off Metrik Lintas Decision Threshold", height=380)


def plot_feature_importance(fi_df: pd.DataFrame, top_n: int = 15) -> go.Figure:
    """Render top-N LightGBM feature importance horizontal bar chart."""
    top = fi_df.head(top_n).sort_values("importance_gain", ascending=True)
    fig = px.bar(
        top,
        x="importance_gain",
        y="feature",
        orientation="h",
        text=top["importance_gain"].map(lambda v: f"{v:,.0f}"),
        color="importance_gain",
        color_continuous_scale="Teal",
    )
    fig.update_traces(textposition="outside")
    fig.update_coloraxes(showscale=False)
    fig.update_xaxes(title_text="LightGBM Split Gain")
    fig.update_yaxes(title_text="")
    return _apply_layout(fig, f"Top {top_n} Fitur Paling Berpengaruh (LightGBM Gain)", height=460)
