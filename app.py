"""
EchoLens — AI-Powered Cardiac Function Analysis
=================================================
Streamlit Dashboard for real-time echocardiogram video analysis.

Run:
    streamlit run app.py
"""

import streamlit as st
import numpy as np
import pandas as pd
import json
import os
import tempfile
import time
from pathlib import Path
from datetime import datetime

import config

# ─────────────────────────────────────────────────
# Page Configuration
# ─────────────────────────────────────────────────
st.set_page_config(
    page_title="EchoLens — AI Cardiac Analysis",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────
# Custom CSS — Premium Dark Theme
# ─────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* Global */
    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* Header */
    .hero-title {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #FF4B4B 0%, #FF6B35 50%, #FFB347 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0;
        letter-spacing: -1px;
    }

    .hero-subtitle {
        text-align: center;
        font-size: 1.1rem;
        color: #888;
        margin-top: -8px;
        margin-bottom: 30px;
        letter-spacing: 0.5px;
    }

    /* Metric Cards */
    .metric-card {
        background: linear-gradient(145deg, #1a1a2e 0%, #16213e 100%);
        border-radius: 16px;
        padding: 24px;
        border: 1px solid rgba(255, 255, 255, 0.05);
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
        text-align: center;
        transition: transform 0.2s ease;
    }

    .metric-card:hover {
        transform: translateY(-2px);
    }

    .metric-value {
        font-size: 3rem;
        font-weight: 800;
        line-height: 1;
        margin: 8px 0;
    }

    .metric-label {
        font-size: 0.85rem;
        color: #888;
        text-transform: uppercase;
        letter-spacing: 1.5px;
    }

    .severity-normal { color: #00D68F; }
    .severity-mild { color: #FFAA00; }
    .severity-moderate { color: #FF6B35; }
    .severity-severe { color: #FF3D71; }

    /* Section Headers */
    .section-header {
        font-size: 1.3rem;
        font-weight: 700;
        margin-top: 24px;
        margin-bottom: 12px;
        display: flex;
        align-items: center;
        gap: 8px;
    }

    /* Explanation Box */
    .explanation-box {
        background: rgba(78, 205, 196, 0.08);
        border-left: 4px solid #4ECDC4;
        border-radius: 0 12px 12px 0;
        padding: 16px 20px;
        font-size: 0.95rem;
        line-height: 1.6;
        color: #ccc;
    }

    /* Footer */
    .footer {
        text-align: center;
        color: #555;
        font-size: 0.8rem;
        margin-top: 40px;
        padding: 16px;
        border-top: 1px solid #222;
    }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    /* Sidebar styling */
    .sidebar-info {
        background: rgba(255, 75, 75, 0.08);
        border-radius: 12px;
        padding: 16px;
        margin-bottom: 16px;
        border: 1px solid rgba(255, 75, 75, 0.15);
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────
# Model Loading (Cached)
# ─────────────────────────────────────────────────
@st.cache_resource
def load_pipeline():
    """Load inference pipeline once (cached across reruns)."""
    try:
        from echolens.inference import EchoLensInference
        pipeline = EchoLensInference()
        return pipeline
    except FileNotFoundError:
        return None


# ─────────────────────────────────────────────────
# Feedback System
# ─────────────────────────────────────────────────
def load_feedback():
    """Load existing feedback data."""
    if os.path.exists(config.FEEDBACK_FILE):
        with open(config.FEEDBACK_FILE, "r") as f:
            return json.load(f)
    return []


def save_feedback(feedback_list):
    """Save feedback data to JSON."""
    config.FEEDBACK_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(config.FEEDBACK_FILE, "w") as f:
        json.dump(feedback_list, f, indent=2)


# ─────────────────────────────────────────────────
# Main App
# ─────────────────────────────────────────────────
def main():
    # ── Header ──
    st.markdown('<h1 class="hero-title">🫀 EchoLens</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="hero-subtitle">AI-Powered Cardiac Function Analysis — '
        'Real-time Spatiotemporal Interpretability for Echocardiograms</p>',
        unsafe_allow_html=True,
    )

    # ── Sidebar ──
    with st.sidebar:
        st.image("https://img.icons8.com/fluency/96/heart-with-pulse.png", width=60)
        st.markdown("### Settings")

        st.markdown("""
        <div class="sidebar-info">
            <strong>🫀 EchoLens</strong> analyzes echocardiogram videos
            to predict Ejection Fraction and visualize cardiac function
            using AI interpretability.
        </div>
        """, unsafe_allow_html=True)

        # File Upload
        uploaded_file = st.file_uploader(
            "📤 Upload Echocardiogram",
            type=["avi", "mp4", "mkv"],
            help="Upload an apical 4-chamber echocardiogram video",
        )

        st.markdown("---")

        # Sample video option
        use_sample = st.button(
            "🎬 Try a Sample Video",
            use_container_width=True,
            help="Load a demo video from the dataset",
        )

        st.markdown("---")

        # Info
        st.markdown("#### 📊 Clinical Thresholds")
        st.markdown("""
        | EF Range | Classification |
        |----------|---------------|
        | ≥ 55% | 🟢 Normal |
        | 40–55% | 🟡 Mild |
        | 30–40% | 🟠 Moderate |
        | < 30% | 🔴 Severe |
        """)

        st.markdown("---")
        st.markdown(
            '<p style="color: #666; font-size: 0.8rem;">'
            '⚠️ For research purposes only. Not a medical device.</p>',
            unsafe_allow_html=True,
        )

    # ── Main Content ──
    pipeline = load_pipeline()

    if pipeline is None:
        st.warning(
            "⚠️ No trained model found. Please train the model first:\n\n"
            "```bash\npython -m echolens.train\n```"
        )
        st.info(
            "After training, a model checkpoint will be saved to "
            f"`{config.CHECKPOINT_DIR / 'best_model.pt'}`"
        )

        # Show architecture info even without a model
        with st.expander("Model Architecture"):
            st.markdown("""
            **EchoLens** uses an enhanced **R(2+1)D-18** spatiotemporal network:

            1. **Input**: 32-frame video clips at 112x112 resolution
            2. **Backbone**: R(2+1)D-18 pretrained on Kinetics-400
            3. **Temporal Attention**: Learned cardiac phase importance
            4. **Multi-Output Heads**: EF + ESV + EDV Regression, HF Classification
            5. **Uncertainty**: MC Dropout (20 samples, 95% CI)
            6. **Interpretability**: Video Grad-CAM with anatomical region analysis
            """)
        return

    # ── Process Video ──
    video_path = None

    if uploaded_file is not None:
        # Save uploaded file temporarily
        suffix = Path(uploaded_file.name).suffix
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_file.read())
            video_path = tmp.name

    elif use_sample:
        # Try to load a sample video from the dataset
        if config.VIDEOS_SUBDIR.exists():
            import random
            videos = list(config.VIDEOS_SUBDIR.glob("*.avi"))
            if videos:
                video_path = str(random.choice(videos))
            else:
                st.error("No sample videos found in the dataset directory.")
                return
        else:
            st.error(
                f"Dataset not found at `{config.VIDEOS_SUBDIR}`. "
                "Please download EchoNet-Dynamic first."
            )
            return

    if video_path is None:
        # Landing state
        st.markdown("---")
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("""
            #### 🎯 Quantification
            Automatically calculates **Ejection Fraction** — the percentage
            of blood pumped per heartbeat.
            """)

        with col2:
            st.markdown("""
            #### 🔍 Interpretability
            **Grad-CAM heatmaps** highlight exactly which regions of the
            heart drive the AI's prediction.
            """)

        with col3:
            st.markdown("""
            #### 👨‍⚕️ Feedback Loop
            Clinicians can **correct** the AI's predictions, enabling
            continuous learning and improvement.
            """)

        st.markdown("---")
        st.markdown(
            '<p style="text-align: center; color: #666; font-size: 1.1rem;">'
            '⬅️ Upload an echocardiogram video or try a sample to get started</p>',
            unsafe_allow_html=True,
        )
        return

    # ── Run Analysis ──
    with st.spinner("🔬 Analyzing cardiac function..."):
        progress = st.progress(0, text="Loading video...")
        time.sleep(0.3)
        progress.progress(20, text="Preprocessing frames...")
        time.sleep(0.2)
        progress.progress(40, text="Running AI model...")

        try:
            result = pipeline.run(video_path, generate_video=True)
        except Exception as e:
            st.error(f"Error during analysis: {str(e)}")
            return

        progress.progress(80, text="Generating interpretability maps...")
        time.sleep(0.2)
        progress.progress(100, text="Complete!")
        time.sleep(0.3)
        progress.empty()

    # ── Results Display ──

    # 1) Main Metrics — 5 cards
    severity_class = f"severity-{result['severity'].lower()}"
    ef_ci_text = (
        f"{result.get('ef_ci_low', result['ef']):.1f} – {result.get('ef_ci_high', result['ef']):.1f}%"
        if result.get('ef_std', 0) > 0 else "N/A"
    )

    c1, c2, c3, c4, c5 = st.columns(5)

    with c1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Ejection Fraction</div>
            <div class="metric-value {severity_class}">{result['ef']:.1f}%</div>
            <div class="metric-label">95% CI: {ef_ci_text}</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        esv_text = f"{result.get('esv', 0):.0f}"
        esv_std_text = f"&plusmn; {result.get('esv_std', 0):.0f} mL" if result.get('esv_std', 0) > 0 else "mL"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">End-Systolic Vol</div>
            <div class="metric-value" style="color: #45B7D1;">{esv_text}</div>
            <div class="metric-label">{esv_std_text}</div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        edv_text = f"{result.get('edv', 0):.0f}"
        edv_std_text = f"&plusmn; {result.get('edv_std', 0):.0f} mL" if result.get('edv_std', 0) > 0 else "mL"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">End-Diastolic Vol</div>
            <div class="metric-value" style="color: #45B7D1;">{edv_text}</div>
            <div class="metric-label">{edv_std_text}</div>
        </div>
        """, unsafe_allow_html=True)

    with c4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Clinical Assessment</div>
            <div class="metric-value {severity_class}">{result['severity']}</div>
            <div class="metric-label">{'Heart Failure Detected' if result['ef'] < 50 else 'Normal Function'}</div>
        </div>
        """, unsafe_allow_html=True)

    with c5:
        conf = max(0, 100 - result.get('ef_std', 0) * 10)
        conf_color = '#00D68F' if conf > 80 else '#FFAA00' if conf > 60 else '#FF3D71'
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Model Confidence</div>
            <div class="metric-value" style="color: {conf_color};">{conf:.0f}%</div>
            <div class="metric-label">&sigma; = {result.get('ef_std', 0):.2f}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # 2) Temporal Attention — Cardiac Phase Importance
    if "temporal_weights" in result and result["temporal_weights"] is not None:
        st.markdown('<div class="section-header">Cardiac Phase Timeline</div>', unsafe_allow_html=True)
        tw = result["temporal_weights"]
        tw_df = pd.DataFrame({
            "Frame": range(len(tw)),
            "Importance": tw,
        })
        st.area_chart(tw_df.set_index("Frame"), color="#FF6B35", height=200)
        peak_frame = int(np.argmax(tw))
        st.caption(
            f"Peak attention at frame {peak_frame}/{len(tw)-1} "
            f"(temporal attention weight: {tw[peak_frame]:.3f}). "
            "Peaks indicate the cardiac phases most relevant to the EF prediction "
            "(typically end-systole or end-diastole)."
        )

    # 3) Video Comparison
    st.markdown('<div class="section-header">Video Analysis</div>', unsafe_allow_html=True)

    vid_col1, vid_col2 = st.columns(2)

    with vid_col1:
        st.markdown("**Original Echocardiogram**")
        st.video(video_path)

    with vid_col2:
        st.markdown("**AI Grad-CAM Overlay**")
        if "overlay_path" in result and os.path.exists(result["overlay_path"]):
            st.video(result["overlay_path"])
        else:
            st.info("Overlay video generation is disabled or failed.")

    # 4) Regional Analysis
    st.markdown('<div class="section-header">Regional Wall Motion Analysis</div>', unsafe_allow_html=True)

    chart_col, explain_col = st.columns([1, 1])

    with chart_col:
        chart_data = pd.DataFrame({
            "Region": result["region_names"],
            "Activation Intensity": result["region_intensities"],
        })
        st.bar_chart(chart_data.set_index("Region"), color="#4ECDC4", height=300)

    with explain_col:
        ci_note = ""
        if result.get('ef_std', 0) > 0:
            ci_note = (
                f"<br><br><strong>Uncertainty Analysis:</strong> "
                f"Prediction confidence interval [{result.get('ef_ci_low', 0):.1f}%, "
                f"{result.get('ef_ci_high', 0):.1f}%] based on {20} MC Dropout samples. "
            )
            if result.get('ef_std', 0) > 5:
                ci_note += "Wide interval suggests the model is less certain about this case."
            else:
                ci_note += "Narrow interval indicates high prediction reliability."

        st.markdown(f"""
        <div class="explanation-box">
            <strong>Clinical Interpretation</strong><br><br>
            {result['explanation']}
            {ci_note}
        </div>
        """, unsafe_allow_html=True)

    # 4) Doctor Feedback Module
    st.markdown("---")
    st.markdown('<div class="section-header">👨‍⚕️ Clinician Feedback Loop</div>', unsafe_allow_html=True)

    with st.expander("📝 Provide Clinical Correction", expanded=False):
        st.markdown(
            "Help improve EchoLens by providing your clinical assessment. "
            "Your corrections are saved locally and contribute to model refinement."
        )

        fb_col1, fb_col2 = st.columns(2)

        with fb_col1:
            corrected_ef = st.slider(
                "Corrected EF (%)",
                min_value=0,
                max_value=100,
                value=int(round(result["ef"])),
                step=1,
                help="Adjust the EF value based on your clinical judgment",
            )

        with fb_col2:
            clinical_notes = st.text_area(
                "Clinical Notes (optional)",
                placeholder="e.g., 'Wall motion abnormality in anterior segment'",
                height=100,
            )

        if st.button("✅ Submit Correction", use_container_width=True):
            feedback = load_feedback()
            entry = {
                "timestamp": datetime.now().isoformat(),
                "video": os.path.basename(video_path),
                "predicted_ef": round(result["ef"], 2),
                "corrected_ef": corrected_ef,
                "error": round(corrected_ef - result["ef"], 2),
                "severity_predicted": result["severity"],
                "clinical_notes": clinical_notes,
            }
            feedback.append(entry)
            save_feedback(feedback)

            st.success(
                f"✓ Correction saved! "
                f"Model predicted {result['ef']:.1f}%, "
                f"your assessment: {corrected_ef}% "
                f"(Δ = {corrected_ef - result['ef']:+.1f}%)"
            )

        # Show feedback stats
        feedback = load_feedback()
        if feedback:
            st.markdown("---")
            st.markdown("**📈 Feedback Statistics**")

            stat_col1, stat_col2, stat_col3 = st.columns(3)
            errors = [f["error"] for f in feedback]

            with stat_col1:
                st.metric("Total Corrections", len(feedback))
            with stat_col2:
                st.metric("Mean Error", f"{np.mean(np.abs(errors)):.1f}%")
            with stat_col3:
                st.metric("Model Bias", f"{np.mean(errors):+.1f}%")

    # ── Footer ──
    st.markdown("""
    <div class="footer">
        <strong>EchoLens</strong> v0.1.0 — Byte 2 Beat Hackathon 2026<br>
        Built with PyTorch, Streamlit, and ❤️<br>
        ⚠️ For research purposes only. Not a certified medical device.
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
