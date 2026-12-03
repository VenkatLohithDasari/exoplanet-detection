"""Offline-ready Streamlit dashboard for Exoplanet Detection & Physical Characterization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.model import load_trained_model, predict_exoplanet_probability
from src.physics import compute_physical_parameters
from src.pipeline import load_light_curve_csv, process_light_curve


ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
STARS_DIR = DATA_DIR / "stars"
METADATA_PATH = DATA_DIR / "stars_metadata.json"
WEIGHTS_PATH = ROOT_DIR / "models" / "exoplanet_cnn.pth"
METRICS_PATH = ROOT_DIR / "models" / "metrics.json"


st.set_page_config(
    page_title="Exoplanet Detection & Characterization",
    page_icon="🪐",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2rem;
    }
    .hero-header {
        background: linear-gradient(135deg, #0f172a 0%, #172554 55%, #0c4a6e 100%);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 14px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.1rem;
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        font-size: 0.95rem;
        color: #cbd5e1;
        margin-top: 0.35rem;
        margin-bottom: 0;
    }
    .verdict-card {
        border-radius: 14px;
        padding: 1.2rem 1.5rem;
        margin-bottom: 1.1rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 1rem;
    }
    .verdict-planet {
        background: linear-gradient(135deg, rgba(6, 78, 59, 0.85), rgba(16, 185, 129, 0.18));
        border: 1.5px solid #10b981;
        box-shadow: 0 0 24px rgba(16, 185, 129, 0.14);
    }
    .verdict-fp {
        background: linear-gradient(135deg, rgba(127, 29, 29, 0.85), rgba(239, 68, 68, 0.18));
        border: 1.5px solid #ef4444;
        box-shadow: 0 0 24px rgba(239, 68, 68, 0.14);
    }
    .verdict-label {
        font-size: 1.55rem;
        font-weight: 800;
        letter-spacing: 0.03em;
        color: #ffffff;
        margin: 0;
    }
    .verdict-sub {
        font-size: 0.92rem;
        color: #e2e8f0;
        margin-top: 0.25rem;
    }
    .verdict-conf-box {
        text-align: right;
    }
    .verdict-conf-val {
        font-size: 2rem;
        font-weight: 800;
        color: #ffffff;
        line-height: 1.1;
    }
    .verdict-conf-cap {
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #cbd5e1;
    }
    .kpi-card {
        background: #111827;
        border: 1px solid #1e293b;
        border-radius: 12px;
        padding: 1rem 1.15rem;
        height: 100%;
    }
    .kpi-title {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94a3b8;
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        font-size: 1.45rem;
        font-weight: 700;
        color: #f8fafc;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.82rem;
        color: #38bdf8;
        margin-top: 0.3rem;
    }
    .stage-card {
        background: #111827;
        border: 1px solid #1e293b;
        border-left: 3px solid #38bdf8;
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.75rem;
    }
    .stage-title {
        font-weight: 700;
        color: #f1f5f9;
        margin-bottom: 0.25rem;
    }
    .stage-desc {
        font-size: 0.88rem;
        color: #cbd5e1;
        margin: 0;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def load_stars_metadata() -> list[dict[str, Any]]:
    if not METADATA_PATH.exists():
        return []
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


@st.cache_resource(show_spinner=False)
def get_cached_model():
    return load_trained_model(WEIGHTS_PATH)


@st.cache_data(show_spinner=False)
def load_metrics() -> dict[str, Any]:
    if not METRICS_PATH.exists():
        return {}
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def _apply_dark_plotly_layout(fig: go.Figure, title: str, xaxis_title: str, yaxis_title: str) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#F1F5F9")),
        template="plotly_dark",
        paper_bgcolor="#111827",
        plot_bgcolor="#0B1120",
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        margin=dict(l=55, r=20, t=48, b=45),
        height=340,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            font=dict(size=11),
        ),
    )
    fig.update_xaxes(gridcolor="rgba(148,163,184,0.12)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.12)", zeroline=False)
    return fig


def _downsample_for_plot(x: np.ndarray, y: np.ndarray, max_points: int = 3500) -> tuple[np.ndarray, np.ndarray]:
    if len(x) <= max_points:
        return x, y
    idx = np.linspace(0, len(x) - 1, max_points, dtype=int)
    return x[idx], y[idx]


def make_raw_chart(res) -> go.Figure:
    x, y = _downsample_for_plot(res.raw_time, res.raw_flux)
    fig = go.Figure()
    fig.add_trace(
        go.Scattergl(
            x=x,
            y=y,
            mode="markers",
            marker=dict(size=3.5, color="#60A5FA", opacity=0.72),
            name="Raw Flux",
        )
    )
    return _apply_dark_plotly_layout(
        fig,
        "1. Raw Noisy Light Curve",
        "Time (BKJD / Days)",
        "Raw Flux",
    )


def make_flattened_chart(res) -> go.Figure:
    x, y = _downsample_for_plot(res.clean_time, res.flat_flux)
    fig = go.Figure()
    fig.add_trace(
        go.Scattergl(
            x=x,
            y=y,
            mode="markers",
            marker=dict(size=3.5, color="#34D399", opacity=0.72),
            name="Flattened Flux",
        )
    )
    fig.add_hline(y=1.0, line_dash="dash", line_color="#94A3B8", line_width=1)
    return _apply_dark_plotly_layout(
        fig,
        "2. Savitzky-Golay Flattened Light Curve",
        "Time (Days)",
        "Normalized Flux",
    )


def make_bls_chart(res) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=res.bls_periods,
            y=res.bls_power,
            mode="lines",
            line=dict(color="#38BDF8", width=1.6),
            name="BLS SNR",
        )
    )
    fig.add_vline(
        x=res.best_period,
        line_dash="dash",
        line_color="#F59E0B",
        line_width=2,
        annotation_text=f"Peak P = {res.best_period:.4f} d",
        annotation_position="top right",
        annotation_font_color="#FBBF24",
    )
    fig.add_trace(
        go.Scatter(
            x=[res.best_period],
            y=[res.bls_snr],
            mode="markers",
            marker=dict(size=9, color="#F59E0B", symbol="diamond"),
            name="Detected Period",
        )
    )
    return _apply_dark_plotly_layout(
        fig,
        "3. Box Least Squares (BLS) Periodogram",
        "Trial Orbital Period (Days)",
        "BLS Signal-to-Noise Power",
    )


def make_phase_folded_chart(res) -> go.Figure:
    fig = go.Figure()

    # Zoom display window slightly wider than local view so transit shape & continuum are both clear
    zoom = min(0.5, max(res.local_half_width * 1.4, 0.10))
    mask = np.abs(res.phase) <= zoom
    px, py = _downsample_for_plot(res.phase[mask], res.phase_flux[mask], max_points=2500)

    fig.add_trace(
        go.Scattergl(
            x=px,
            y=py,
            mode="markers",
            marker=dict(size=3.5, color="rgba(148, 163, 184, 0.40)"),
            name="Folded Cadences",
        )
    )

    g_mask = np.abs(res.global_phase) <= zoom
    fig.add_trace(
        go.Scatter(
            x=res.global_phase[g_mask],
            y=res.global_flux_binned[g_mask],
            mode="lines+markers",
            line=dict(color="#38BDF8", width=2.2),
            marker=dict(size=5, color="#38BDF8"),
            name="Global Binned",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=res.local_phase,
            y=res.local_flux_binned,
            mode="lines+markers",
            line=dict(color="#F43F5E", width=2.5),
            marker=dict(size=5, color="#FB7185"),
            name="Local Transit Dip (61 bins)",
        )
    )
    fig.add_hline(y=1.0, line_dash="dot", line_color="#64748B", line_width=1)
    return _apply_dark_plotly_layout(
        fig,
        "4. Phase-Folded Transit Dip (Centered at Phase 0)",
        "Orbital Phase",
        "Normalized Flux",
    )


def make_confusion_matrix_chart(cm: list[list[int]]) -> go.Figure:
    z = np.array(cm, dtype=int)
    labels = ["False Positive / Noise (0)", "Exoplanet Transit (1)"]
    total = max(int(z.sum()), 1)
    text = [
        [f"{z[r, c]}<br>({z[r, c] / total * 100:.1f}%)" for c in range(2)]
        for r in range(2)
    ]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=labels,
            y=labels,
            text=text,
            texttemplate="%{text}",
            textfont=dict(size=14, color="#FFFFFF"),
            colorscale="Blues",
            showscale=True,
        )
    )
    fig.update_layout(
        title=dict(text="Test Set Confusion Matrix", font=dict(size=15, color="#F1F5F9")),
        template="plotly_dark",
        paper_bgcolor="#111827",
        plot_bgcolor="#0B1120",
        xaxis_title="Predicted Label",
        yaxis_title="True Label",
        yaxis=dict(autorange="reversed"),
        height=380,
        margin=dict(l=60, r=20, t=50, b=55),
    )
    return fig


def make_training_curves_chart(history: dict[str, list[float]]) -> go.Figure:
    epochs = history.get("epoch", [])
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Loss Curve (BCE)", "Accuracy Curve"),
        horizontal_spacing=0.12,
    )
    fig.add_trace(
        go.Scatter(x=epochs, y=history.get("train_loss", []), name="Train Loss", line=dict(color="#38BDF8", width=2)),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=epochs, y=history.get("val_loss", []), name="Val Loss", line=dict(color="#F59E0B", width=2)),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=epochs, y=history.get("train_acc", []), name="Train Acc", line=dict(color="#10B981", width=2)),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(x=epochs, y=history.get("val_acc", []), name="Val Acc", line=dict(color="#A855F7", width=2)),
        row=1,
        col=2,
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#111827",
        plot_bgcolor="#0B1120",
        height=380,
        margin=dict(l=50, r=20, t=50, b=45),
        legend=dict(orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.5),
    )
    fig.update_xaxes(title_text="Epoch", gridcolor="rgba(148,163,184,0.12)")
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.12)")
    return fig


def run_detection_analysis(
    time: np.ndarray,
    flux: np.ndarray,
    stellar_radius_solar: float,
    target_name: str,
    ground_truth: str | None = None,
    description: str | None = None,
) -> dict[str, Any]:
    model, device = get_cached_model()
    pipeline_res = process_light_curve(time, flux)
    prob = predict_exoplanet_probability(
        model,
        pipeline_res.global_view,
        pipeline_res.local_view,
        device=device,
    )
    phys = compute_physical_parameters(
        period_days=pipeline_res.best_period,
        epoch_days=pipeline_res.best_t0,
        duration_days=pipeline_res.best_duration,
        depth_fraction=pipeline_res.best_depth,
        stellar_radius_solar=stellar_radius_solar,
    )
    return {
        "target_name": target_name,
        "ground_truth": ground_truth,
        "description": description,
        "pipeline_res": pipeline_res,
        "exoplanet_prob": prob,
        "is_planet": prob >= 0.5,
        "physics": phys,
    }


def render_kpi_card(title: str, value: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-title">{title}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.markdown(
        """
        <div class="hero-header">
            <p class="hero-title">Exoplanet Detection & Physical Characterization</p>
            <p class="hero-subtitle">
                100% Offline Kepler Photometry Pipeline &bull; Savitzky-Golay Detrending &bull;
                Box Least Squares (BLS) &bull; PyTorch Dual-View 1D CNN
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    stars_meta = load_stars_metadata()
    if not stars_meta:
        st.error("Cached Kepler data not found. Run `python prepare_data.py` first.")
        st.stop()
    if not WEIGHTS_PATH.exists():
        st.error("Trained model weights not found at `models/exoplanet_cnn.pth`. Run `python train_model.py` first.")
        st.stop()

    # Sidebar controls
    with st.sidebar:
        st.header("Target Selection")
        star_names = [item["name"] for item in stars_meta]
        selected_name = st.selectbox(
            "Pre-cached NASA Kepler Stars",
            options=star_names,
            index=0,
        )
        selected_meta = next(item for item in stars_meta if item["name"] == selected_name)

        st.caption(
            f"**Quarter:** Q{selected_meta.get('quarter', '?')} &bull; "
            f"**R\\*:** {selected_meta['stellar_radius_solar']:.3f} R\u2609 &bull; "
            f"**Points:** {selected_meta.get('n_points', '?')}"
        )
        st.info(selected_meta["description"])

        st.divider()
        st.subheader("Custom CSV Upload (Optional)")
        uploaded_file = st.file_uploader(
            "Upload light curve CSV (`time`, `flux`)",
            type=["csv"],
        )
        custom_radius = st.number_input(
            "Custom Star Radius (R\u2609)",
            min_value=0.1,
            max_value=20.0,
            value=1.0,
            step=0.05,
            disabled=(uploaded_file is None),
        )

        run_clicked = st.button(
            "Run Detection Pipeline",
            type="primary",
            use_container_width=True,
        )

    # Determine whether to run on startup or when Run Detection Pipeline is clicked
    if "analysis_output" not in st.session_state or run_clicked:
        with st.spinner("Running signal processing, BLS periodogram, and Dual-View 1D CNN..."):
            if uploaded_file is not None:
                try:
                    t_arr, f_arr = load_light_curve_csv(uploaded_file)
                    st.session_state["analysis_output"] = run_detection_analysis(
                        time=t_arr,
                        flux=f_arr,
                        stellar_radius_solar=float(custom_radius),
                        target_name=uploaded_file.name,
                        ground_truth="Custom Uploaded CSV",
                        description="User-provided light curve processed offline.",
                    )
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Failed to parse uploaded CSV: {exc}")
                    st.stop()
            else:
                csv_path = STARS_DIR / selected_meta["csv_file"]
                t_arr, f_arr = load_light_curve_csv(csv_path)
                st.session_state["analysis_output"] = run_detection_analysis(
                    time=t_arr,
                    flux=f_arr,
                    stellar_radius_solar=float(selected_meta["stellar_radius_solar"]),
                    target_name=selected_meta["name"],
                    ground_truth=selected_meta["ground_truth"],
                    description=selected_meta["description"],
                )

    tab1, tab2 = st.tabs(["Live Exoplanet Detector", "Model Architecture & Evaluation"])

    with tab1:
        out = st.session_state["analysis_output"]
        is_planet = out["is_planet"]
        prob = out["exoplanet_prob"]
        confidence = (prob if is_planet else 1.0 - prob) * 100.0
        phys = out["physics"]
        res = out["pipeline_res"]

        if out["target_name"] != selected_name and uploaded_file is None:
            st.warning(
                f"Showing last run for **{out['target_name']}**. Click **Run Detection Pipeline** "
                f"in the sidebar to analyze **{selected_name}**."
            )

        verdict_cls = "verdict-planet" if is_planet else "verdict-fp"
        verdict_text = "CONFIRMED EXOPLANET" if is_planet else "FALSE POSITIVE / NO PLANET"
        sub_info = (
            f"Target: <b>{out['target_name']}</b> &bull; "
            f"Catalog Reference: <b>{out['ground_truth']}</b> &bull; "
            f"P(Exoplanet) = {prob:.4f}"
        )

        st.markdown(
            f"""
            <div class="verdict-card {verdict_cls}">
                <div>
                    <div class="verdict-label">{verdict_text}</div>
                    <div class="verdict-sub">{sub_info}</div>
                </div>
                <div class="verdict-conf-box">
                    <div class="verdict-conf-val">{confidence:.1f}%</div>
                    <div class="verdict-conf-cap">1D CNN Confidence</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # KPI Metrics Row
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_kpi_card(
                "Orbital Period",
                f"{phys.orbital_period_days:.4f} days",
                f"BLS SNR: {res.bls_snr:.2f}",
            )
        with c2:
            render_kpi_card(
                "Transit Depth (\u03b4)",
                f"{phys.transit_depth_ppm:,.0f} ppm",
                f"{phys.transit_depth_percent:.4f}% flux drop",
            )
        with c3:
            render_kpi_card(
                "Transit Duration",
                f"{phys.transit_duration_hours:.2f} hrs",
                f"Epoch t\u2080: {phys.transit_epoch_days:.2f} d",
            )
        with c4:
            if is_planet:
                rad_sub = f"{phys.planet_radius_jupiter:.3f} R_J &bull; {phys.size_category}"
            else:
                rad_sub = f"{phys.planet_radius_jupiter:.3f} R_J (apparent BLS fit)"
            render_kpi_card(
                "Est. Planet Radius",
                f"{phys.planet_radius_earth:.2f} R\u2295",
                rad_sub,
            )

        st.write("")
        # 2x2 Interactive Plotly Charts
        row1_col1, row1_col2 = st.columns(2)
        with row1_col1:
            st.plotly_chart(make_raw_chart(res), use_container_width=True)
        with row1_col2:
            st.plotly_chart(make_flattened_chart(res), use_container_width=True)

        row2_col1, row2_col2 = st.columns(2)
        with row2_col1:
            st.plotly_chart(make_bls_chart(res), use_container_width=True)
        with row2_col2:
            st.plotly_chart(make_phase_folded_chart(res), use_container_width=True)

    with tab2:
        metrics = load_metrics()
        if not metrics:
            st.warning("Model metrics not found at `models/metrics.json`. Run `python train_model.py`.")
        else:
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                render_kpi_card(
                    "Test Accuracy",
                    f"{metrics['accuracy'] * 100:.2f}%",
                    f"Test samples: {metrics['dataset']['test_samples']}",
                )
            with m2:
                render_kpi_card(
                    "Precision",
                    f"{metrics['precision'] * 100:.2f}%",
                    "Positive predictive value",
                )
            with m3:
                render_kpi_card(
                    "Recall",
                    f"{metrics['recall'] * 100:.2f}%",
                    "True positive detection rate",
                )
            with m4:
                render_kpi_card(
                    "F1-Score",
                    f"{metrics['f1'] * 100:.2f}%",
                    f"Trained on: {metrics['dataset']['device'].upper()}",
                )

            st.write("")
            eval_col1, eval_col2 = st.columns([1, 1.5])
            with eval_col1:
                st.plotly_chart(
                    make_confusion_matrix_chart(metrics["confusion_matrix"]),
                    use_container_width=True,
                )
            with eval_col2:
                st.plotly_chart(
                    make_training_curves_chart(metrics["training_history"]),
                    use_container_width=True,
                )

        st.subheader("4-Stage Scientific Pipeline & Dual-View 1D CNN Architecture")
        arch_col1, arch_col2 = st.columns(2)
        with arch_col1:
            st.markdown(
                """
                <div class="stage-card">
                    <div class="stage-title">Stage 1 &mdash; Offline Data Ingestion (prepare_data.py)</div>
                    <p class="stage-desc">
                        Caches single-quarter NASA Kepler light curves locally as CSVs alongside
                        stellar radii (R<sub>*</sub>) and ground-truth metadata for 100% offline execution.
                    </p>
                </div>
                <div class="stage-card">
                    <div class="stage-title">Stage 2 &mdash; Signal Processing (src/pipeline.py)</div>
                    <p class="stage-desc">
                        Strips NaNs and &gt;5&sigma; upward cosmic-ray spikes, flattens stellar variability
                        via iterative Savitzky-Golay filtering, runs a Box Least Squares (BLS) periodogram,
                        and phase-folds into 201-bin Global and 61-bin Local views.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with arch_col2:
            st.markdown(
                """
                <div class="stage-card">
                    <div class="stage-title">Stage 3 &mdash; Physical Characterization (src/physics.py)</div>
                    <p class="stage-desc">
                        Extracts orbital period (P), transit depth (&delta; in % &amp; ppm), and duration (hrs),
                        then estimates planet radius via R<sub>p</sub> = R<sub>*</sub>&radic;&delta; in
                        R<sub>&oplus;</sub> and R<sub>J</sub> with size classification.
                    </p>
                </div>
                <div class="stage-card">
                    <div class="stage-title">Stage 4 &mdash; Dual-View 1D CNN (src/model.py)</div>
                    <p class="stage-desc">
                        Two parallel Conv1d branches inspect the <b>201-bin Global View</b> (full-orbit context
                        &amp; secondary eclipses) and <b>61-bin Local View</b> (U-shaped transit vs. V-shaped EB),
                        concatenating 512 + 256 features into Dense(128)&rarr;Dense(64)&rarr;Sigmoid.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )


if __name__ == "__main__":
    main()
