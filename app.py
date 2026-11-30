"""Streamlit ML Analytics Dashboard for Hotel Booking Cancellation Prediction."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.charts import (
    compute_threshold_metrics,
    plot_calibration_curve,
    plot_confusion_matrix_from_counts,
    plot_drift_comparison,
    plot_feature_importance,
    plot_model_comparison_bar,
    plot_roc_and_pr_curves,
    plot_threshold_tradeoff,
    plot_training_curves,
)
from src.data_loader import (
    extract_uploaded_bundle,
    get_artifact_status,
    load_eda_aggregates,
    load_eval_predictions,
    load_feature_importance,
    load_metrics_summary,
    load_training_history,
)

st.set_page_config(
    page_title="Hotel Booking ML Analytics",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _render_sidebar(status: dict[str, bool], summary: dict) -> str:
    """Render sidebar controls, artifact checklist, and Colab zip uploader."""
    with st.sidebar:
        st.title("🏨 Hotel ML Dashboard")
        split_mode = st.radio(
            "Benchmark Split Mode",
            options=["Chronological", "Stratified"],
            help=(
                "Chronological (Jun–Aug 2017) menguji ketahanan terhadap concept drift. "
                "Stratified (2015–2017) menguji performa acak lintas seluruh tahun."
            ),
        )

        st.divider()
        st.subheader("📦 Sinkronisasi dari Colab")
        uploaded = st.file_uploader(
            "Upload streamlit_bundle.zip",
            type=["zip"],
            help="Jalankan cell ekspor di akhir train/train4.ipynb pada Google Colab, lalu upload file zip di sini.",
        )
        if uploaded is not None:
            extracted = extract_uploaded_bundle(uploaded.getvalue())
            if extracted:
                st.success(f"Berhasil memuat {len(extracted)} file: {', '.join(extracted)}")
                st.rerun()
            else:
                st.warning("Zip tidak berisi file artefak yang dikenali.")

        st.divider()
        st.subheader("Status Artefak Lokal")
        labels = {
            "metrics_summary": "Benchmark Metrics JSON",
            "training_history": "Epoch Training History",
            "chrono_predictions": "Chrono Test Predictions",
            "stratified_predictions": "Stratified Test Predictions",
            "feature_importance": "LightGBM Feature Importance",
            "raw_dataset": "Dataset hotel_bookings.csv",
        }
        for key, label in labels.items():
            icon = "✅" if status.get(key) else "⬜"
            st.caption(f"{icon} {label}")

        source_tag = summary.get("source", "unknown")
        st.caption(f"Sumber aktif: `{source_tag}`")
    return split_mode


def _render_benchmark_tab(summary: dict, split_mode: str) -> None:
    """Render Tab 1: Model Benchmark KPIs, comparison chart, and concept drift."""
    chrono_dict = summary.get("chrono_results", {})
    strat_dict = summary.get("stratified_results", {})
    active_dict = chrono_dict if split_mode == "Chronological" else strat_dict

    if not active_dict:
        st.warning("Data benchmark belum tersedia di `artifacts_streamlit/metrics_summary.json`.")
        return

    bench_df = pd.DataFrame(active_dict).T
    best_auc_model = bench_df["ROC-AUC"].idxmax()
    best_f1_model = bench_df["F1"].idxmax()
    best_brier_model = bench_df["Brier Score"].idxmin()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best ROC-AUC", f"{bench_df['ROC-AUC'].max():.4f}", help=best_auc_model)
    c2.metric("Best PR-AUC", f"{bench_df['PR-AUC'].max():.4f}")
    c3.metric("Best F1-Score", f"{bench_df['F1'].max():.4f}", help=best_f1_model)
    c4.metric("Best Brier Score", f"{bench_df['Brier Score'].min():.4f}", help=best_brier_model)

    col_left, col_right = st.columns([1.25, 1.0])
    with col_left:
        metric_choice = st.selectbox(
            "Pilih Metrik untuk Visualisasi Komparasi",
            options=["ROC-AUC", "PR-AUC", "F1", "Accuracy", "Precision", "Recall", "Brier Score"],
            index=0,
        )
        st.plotly_chart(plot_model_comparison_bar(bench_df, metric_choice), use_container_width=True)

    with col_right:
        if chrono_dict and strat_dict:
            chrono_df = pd.DataFrame(chrono_dict).T
            strat_df = pd.DataFrame(strat_dict).T
            st.plotly_chart(plot_drift_comparison(chrono_df, strat_df), use_container_width=True)

    st.subheader(f"Tabel Evaluasi Lengkap ({split_mode} Hold-Out Test Set)")
    styled = bench_df.style.format("{:.4f}").highlight_max(
        subset=["Accuracy", "ROC-AUC", "PR-AUC", "F1", "Precision", "Recall"],
        color="#1E3A8A",
    ).highlight_min(
        subset=["Brier Score"],
        color="#065F46",
    )
    st.dataframe(styled, use_container_width=True)

    weights = summary.get("ensemble_weights", {})
    platt = summary.get("platt_params", {})
    thresholds = summary.get("thresholds", {})
    if weights:
        st.info(
            f"**Konfigurasi Hybrid Ensemble v4 (Chronological):** "
            f"SlimTabularResNet (`{weights.get('nn', 0):.2f}`) + "
            f"LightGBM (`{weights.get('lgb', 0):.2f}`) + "
            f"HistGB (`{weights.get('hgb', 0):.2f}`) | "
            f"Platt Scaling (`a={platt.get('a', 1.0):.4f}, b={platt.get('b', 0.0):.4f}`) | "
            f"Optimal Thresholds: Acc=`{thresholds.get('acc', 0.5):.4f}`, F1=`{thresholds.get('f1', 0.5):.4f}`"
        )


def _render_training_tab(history_df: pd.DataFrame) -> None:
    """Render Tab 2: Epoch-by-epoch Neural Network training curves."""
    if history_df.empty:
        st.info("Belum ada `training_history.csv`. Jalankan sel ekspor di Colab untuk melihat kurva per epoch.")
        return

    experiments = sorted(history_df["experiment"].unique().tolist())
    selected_exp = st.selectbox("Pilih Eksperimen Neural Network", options=experiments)

    st.plotly_chart(plot_training_curves(history_df, selected_exp), use_container_width=True)

    if "train4 SlimTabularResNet" not in experiments:
        st.caption(
            "Catatan: Saat ini menampilkan log epoch dari output notebook `train1-v1.ipynb` dan `train3.ipynb`. "
            "Upload `streamlit_bundle.zip` dari `train4.ipynb` di sidebar untuk menampilkan kurva 3-seed `SlimTabularResNet`."
        )

    sub = history_df[history_df["experiment"] == selected_exp]
    with st.expander("Lihat Data Mentah Epoch"):
        st.dataframe(sub, use_container_width=True)


def _render_business_simulator(tn: int, fp: int, fn: int, tp: int) -> None:
    """Render hotel operational cost simulator from Confusion Matrix counts."""
    st.subheader("💼 Simulator Dampak Operasional & Biaya Bisnis")
    b1, b2, b3 = st.columns(3)
    fn_cost = b1.number_input("Estimasi Rugi 1 Kamar Kosong / FN ($)", min_value=0, value=120, step=10)
    fp_cost = b2.number_input("Estimasi Biaya Walk/Relokasi / FP ($)", min_value=0, value=180, step=10)
    tp_save = b3.number_input("Nilai Terselamatkan per Prediksi Tepat / TP ($)", min_value=0, value=85, step=5)

    total_fn_loss = fn * fn_cost
    total_fp_loss = fp * fp_cost
    gross_saved = tp * tp_save
    net_impact = gross_saved - total_fp_loss

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Missed Cancellations (FN)", f"{fn:,}", f"-${total_fn_loss:,} empty room loss", delta_color="inverse")
    m2.metric("False Alarms (FP)", f"{fp:,}", f"-${total_fp_loss:,} walk risk", delta_color="inverse")
    m3.metric("Detected Cancellations (TP)", f"{tp:,}", f"+${gross_saved:,} overbooking gain")
    m4.metric("Net Operational Gain", f"${net_impact:,}")


def _render_evaluation_tab(eval_arrays: dict, summary: dict, split_mode: str) -> None:
    """Render Tab 3: ROC, PR, Calibration curves, and interactive Threshold Simulator."""
    if eval_arrays and "y_test" in eval_arrays:
        y_true = eval_arrays["y_test"].astype(int)
        model_map = {}
        key_labels = {
            "ens_probs_cal": "Hybrid Ensemble (Platt)",
            "ens_probs_raw": "Hybrid Ensemble (Raw)",
            "lgb_probs": "LightGBM v4",
            "hgb_probs": "HistGB v4",
            "nn_probs_cal": "SlimResNet 3-Seed (Platt)",
            "nn_probs_raw": "SlimResNet (Raw)",
        }
        for key, label in key_labels.items():
            if key in eval_arrays:
                model_map[label] = eval_arrays[key]

        selected_models = st.multiselect(
            "Model yang Ditampilkan di Kurva Evaluasi",
            options=list(model_map.keys()),
            default=list(model_map.keys())[:3],
        )
        if selected_models:
            filtered = {k: model_map[k] for k in selected_models}
            st.plotly_chart(plot_roc_and_pr_curves(y_true, filtered), use_container_width=True)
            st.plotly_chart(plot_calibration_curve(y_true, filtered), use_container_width=True)

        st.divider()
        st.subheader("🎚️ Interactive Decision Threshold & Confusion Matrix")
        target_model = st.selectbox("Pilih Model untuk Simulasi Threshold", options=list(model_map.keys()), index=0)
        y_prob = model_map[target_model]

        thresholds = summary.get("thresholds", {})
        preset_col1, preset_col2, preset_col3 = st.columns([1, 1, 2])
        if "sim_threshold" not in st.session_state:
            st.session_state.sim_threshold = float(thresholds.get("acc", 0.465))

        if preset_col1.button("Preset: Default (0.50)"):
            st.session_state.sim_threshold = 0.50
        if preset_col2.button(f"Preset: Max F1 ({thresholds.get('f1', 0.34):.2f})"):
            st.session_state.sim_threshold = float(thresholds.get("f1", 0.34))

        thr = st.slider(
            "Geser Decision Threshold",
            min_value=0.10,
            max_value=0.90,
            value=float(st.session_state.sim_threshold),
            step=0.01,
        )
        st.session_state.sim_threshold = thr

        m = compute_threshold_metrics(y_true, y_prob, thr)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Accuracy", f"{m['accuracy']:.2%}")
        k2.metric("Precision", f"{m['precision']:.2%}")
        k3.metric("Recall", f"{m['recall']:.2%}")
        k4.metric("F1-Score", f"{m['f1']:.4f}")

        c_left, c_right = st.columns(2)
        with c_left:
            st.plotly_chart(
                plot_confusion_matrix_from_counts(m["tn"], m["fp"], m["fn"], m["tp"], thr),
                use_container_width=True,
            )
        with c_right:
            st.plotly_chart(plot_threshold_tradeoff(y_true, y_prob), use_container_width=True)

        _render_business_simulator(m["tn"], m["fp"], m["fn"], m["tp"])
    else:
        st.info(
            f"Kurva ROC/PR/Calibration interaktif & slider threshold dinamis untuk split **{split_mode}** "
            "membutuhkan `test_eval_predictions.npz` dari Colab (`streamlit_bundle.zip`). "
            "Di bawah ini ditampilkan **Operational Breakdown** dari snapshot `train4.ipynb`:"
        )
        op = summary.get("chrono_operational_breakdown", {})
        if op:
            st.plotly_chart(
                plot_confusion_matrix_from_counts(
                    op["tn"], op["fp"], op["fn"], op["tp"], op["threshold"]
                ),
                use_container_width=True,
            )
            _render_business_simulator(op["tn"], op["fp"], op["fn"], op["tp"])


def _render_eda_and_fi_tab(eda: dict, fi_df: pd.DataFrame) -> None:
    """Render Tab 4: Dataset insights from hotel_bookings.csv and Feature Importance."""
    if not fi_df.empty:
        top_n = st.slider("Jumlah Top Fitur yang Ditampilkan", min_value=5, max_value=30, value=15)
        st.plotly_chart(plot_feature_importance(fi_df, top_n=top_n), use_container_width=True)
    else:
        st.info(
            "Ranking Feature Importance LightGBM akan muncul otomatis setelah Anda upload "
            "`streamlit_bundle.zip` dari `train4.ipynb` (Colab)."
        )

    st.divider()
    st.subheader("📊 Ringkasan Dataset & Concept Drift (`hotel_bookings.csv`)")
    if not eda:
        st.warning("File `hotel_bookings.csv` tidak ditemukan di root workspace.")
        return

    e1, e2, e3 = st.columns(3)
    e1.metric("Raw Rows", f"{eda['raw_rows']:,}")
    e2.metric("Cleaned Rows (Deduplicated)", f"{eda['cleaned_rows']:,}")
    e3.metric("Overall Cancellation Rate", f"{eda['overall_cancel_rate']:.2%}")

    monthly = eda["monthly"]
    fig_time = make_subplots(specs=[[{"secondary_y": True}]])
    fig_time.add_trace(
        go.Bar(x=monthly["year_month"], y=monthly["bookings"], name="Booking Volume", marker_color="#3B82F6", opacity=0.55),
        secondary_y=False,
    )
    fig_time.add_trace(
        go.Scatter(
            x=monthly["year_month"], y=monthly["cancel_rate"] * 100,
            name="Cancellation Rate (%)", mode="lines+markers", line=dict(color="#F59E0B", width=2.5),
        ),
        secondary_y=True,
    )
    fig_time.update_layout(
        title="Volume Booking & Tingkat Pembatalan Bulanan (2015–2017)",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17,24,39,0.45)",
        height=400,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig_time.update_yaxes(title_text="Jumlah Booking", secondary_y=False)
    fig_time.update_yaxes(title_text="Cancel Rate (%)", secondary_y=True)
    st.plotly_chart(fig_time, use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        dep = eda["by_deposit"].copy()
        dep["cancel_pct"] = dep["cancel_rate"] * 100
        fig_dep = px.bar(
            dep, x="deposit_type", y="cancel_pct", text=dep["cancel_pct"].map(lambda v: f"{v:.1f}%"),
            color="deposit_type", title="Tingkat Pembatalan per Deposit Type", template="plotly_dark",
        )
        fig_dep.update_traces(textposition="outside")
        fig_dep.update_layout(showlegend=False, paper_bgcolor="rgba(0,0,0,0)", yaxis_range=[0, 110])
        st.plotly_chart(fig_dep, use_container_width=True)

    with col_b:
        lead = eda["by_lead"].copy()
        lead["cancel_pct"] = lead["cancel_rate"] * 100
        fig_lead = px.bar(
            lead, x="lead_bucket", y="cancel_pct", text=lead["cancel_pct"].map(lambda v: f"{v:.1f}%"),
            color="cancel_pct", color_continuous_scale="Oranges",
            title="Tingkat Pembatalan Berdasarkan Lead Time", template="plotly_dark",
        )
        fig_lead.update_traces(textposition="outside")
        fig_lead.update_coloraxes(showscale=False)
        fig_lead.update_layout(paper_bgcolor="rgba(0,0,0,0)", yaxis_range=[0, 80])
        st.plotly_chart(fig_lead, use_container_width=True)


def main() -> None:
    """Entrypoint for the Streamlit Hotel Booking ML Analytics Dashboard."""
    status = get_artifact_status()
    summary = load_metrics_summary()
    history_df = load_training_history()
    fi_df = load_feature_importance()
    eda = load_eda_aggregates()

    split_mode = _render_sidebar(status, summary)
    eval_arrays = load_eval_predictions(split_mode)

    st.title("🏨 Hotel Booking Cancellation — ML Analytics Dashboard")
    st.caption(
        "Visualisasi komparatif model Neural Network (`SlimTabularResNet` / `Plain MLP`) dan "
        "Gradient Boosted Trees (`LightGBM` / `HistGB`) pada dataset `hotel_bookings.csv`."
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Model Benchmark & Drift",
        "📈 Training Diagnostics (NN)",
        "🎯 Evaluasi Kurva & Simulator",
        "🔍 Dataset Insights & Features",
    ])

    with tab1:
        _render_benchmark_tab(summary, split_mode)
    with tab2:
        _render_training_tab(history_df)
    with tab3:
        _render_evaluation_tab(eval_arrays, summary, split_mode)
    with tab4:
        _render_eda_and_fi_tab(eda, fi_df)


if __name__ == "__main__":
    main()
