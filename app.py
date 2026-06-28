import streamlit as st
import numpy as np
import torch
import pickle
import matplotlib.pyplot as plt
import sys
import os

sys.path.insert(0, '.')
from src.models.cnn1d import CNN1D
from src.models.maml_model import MAML
from src.data.preprocessor import process_subject
from src.data.loader import load_subject

# ─── Page Config ─────────────────────────────────────
st.set_page_config(
    page_title="Stress Detector",
    page_icon="🧠",
    layout="wide"
)

# ─── Load Model ──────────────────────────────────────
@st.cache(allow_output_mutation=True)
def load_model():
    model = CNN1D()
    model.load_state_dict(
        torch.load('results/models/maml_improved.pth',
                   map_location='cpu')
    )
    return MAML(model)

maml = load_model()

# ─── Header ──────────────────────────────────────────
st.title("🧠 Personalized Stress Detection")
st.markdown("**Few-Shot Health Monitoring using Meta-Learning (MAML)**")
st.markdown("---")

# ─── Sidebar ─────────────────────────────────────────
st.sidebar.title("⚙️ Settings")
mode = st.sidebar.radio(
    "Choose Mode:",
    ["🎮 Demo Mode (WESAD)", "📁 Upload Your Data"]
)
n_support = st.sidebar.slider(
    "Adaptation examples per class:", 2, 10, 5
)
st.sidebar.markdown("---")
st.sidebar.markdown("**About**")
st.sidebar.markdown(
    "This system adapts to a new user using only "
    "a few labeled examples via MAML meta-learning."
)

# ─── Demo Mode ───────────────────────────────────────
if "Demo" in mode:
    st.header("🎮 Demo Mode — WESAD Test Subjects")

    subject = st.selectbox(
        "Select a test subject:",
        ["S16", "S17"],
        help="These subjects were never seen during training"
    )

    if st.button("▶ Run Analysis"):
        with st.spinner(f"Loading and processing {subject}..."):
            # Load subject
            folder = f"data/WESAD/{subject}"
            raw    = load_subject(folder)
            X, y, sids = process_subject(raw)

        st.success(f"Loaded {subject}: {len(X)} windows")

        # Show signal preview
        st.subheader("📊 Raw Signal Preview")
        col1, col2 = st.columns(2)

        with col1:
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.plot(X[10][0][:], color='red', linewidth=0.8)
            ax.set_title('BVP Signal (one window)')
            ax.set_xlabel('Sample')
            ax.set_ylabel('Amplitude')
            st.pyplot(fig)
            plt.close()

        with col2:
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.plot(X[10][1][:], color='blue', linewidth=0.8)
            ax.set_title('EDA Signal (one window)')
            ax.set_xlabel('Sample')
            ax.set_ylabel('Microsiemens')
            st.pyplot(fig)
            plt.close()

        # MAML adaptation and prediction
        st.subheader("⚡ MAML Adaptation")
        st.markdown(
            f"Adapting to **{subject}** using "
            f"**{n_support} examples per class** ({n_support*2} total)..."
        )

        with st.spinner("Adapting model..."):
            # Sample support set
            stress_idx   = np.where(y == 1)[0]
            baseline_idx = np.where(y == 0)[0]

            support_stress   = X[stress_idx[:n_support]]
            support_baseline = X[baseline_idx[:n_support]]
            support_X = np.concatenate(
                [support_baseline, support_stress], axis=0
            )
            support_y = np.array(
                [0]*n_support + [1]*n_support
            )

            # Adapt
            support_X_t = torch.FloatTensor(support_X)
            support_y_t = torch.LongTensor(support_y)
            adapted     = maml.inner_loop(support_X_t, support_y_t)

            # Predict on all windows
            adapted.eval()
            with torch.no_grad():
                outputs = adapted(torch.FloatTensor(X))
                probs   = torch.softmax(outputs, dim=1).numpy()
                preds   = outputs.argmax(dim=1).numpy()

        # Results
        st.subheader("📈 Results")
        accuracy = (preds == y).mean()

        col1, col2, col3 = st.columns(3)
        col1.metric("Accuracy", f"{accuracy:.1%}")
        col2.metric("Stress Windows", f"{(preds==1).sum()}")
        col3.metric("Baseline Windows", f"{(preds==0).sum()}")

        # Stress timeline
        st.subheader("🕐 Stress Timeline")
        fig, axes = plt.subplots(2, 1, figsize=(12, 5))

        axes[0].plot(probs[:, 1], color='red',
                     linewidth=0.8, alpha=0.7)
        axes[0].axhline(y=0.5, color='black',
                        linestyle='--', alpha=0.5)
        axes[0].fill_between(range(len(probs)),
                             probs[:, 1], 0.5,
                             where=probs[:, 1] > 0.5,
                             color='red', alpha=0.3,
                             label='Stress')
        axes[0].set_title('Stress Probability Over Time')
        axes[0].set_ylabel('Stress Probability')
        axes[0].legend()

        axes[1].plot(y, color='green',
                     linewidth=0.8, label='True Label')
        axes[1].plot(preds, color='red',
                     linewidth=0.8, alpha=0.7,
                     label='Predicted')
        axes[1].set_title('True vs Predicted Labels')
        axes[1].set_ylabel('Label (0=Baseline, 1=Stress)')
        axes[1].legend()

        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        # Signal importance
        st.subheader("🔍 Signal Importance (SHAP)")
        importance = [0.00609, 0.02171, 0.00315]
        signals    = ['BVP', 'EDA', 'ACC']
        colors     = ['red', 'blue', 'green']

        fig, ax = plt.subplots(figsize=(6, 3))
        bars = ax.bar(signals, importance,
                      color=colors, alpha=0.7)
        ax.set_title('Which sensor matters most?')
        ax.set_ylabel('Mean |SHAP Value|')
        for bar, val in zip(bars, importance):
            ax.text(
                bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.0001,
                f'{val:.4f}', ha='center'
            )
        st.pyplot(fig)
        plt.close()

        st.success("Analysis complete!")

# ─── Upload Mode ─────────────────────────────────────
else:
    st.header("📁 Upload Your Own Data")
    st.markdown(
        "Upload a CSV file with columns: "
        "`BVP, EDA, ACC_x, ACC_y, ACC_z`"
    )
    st.info(
        "💡 Try with real exported WESAD data: "
        "`data/real_S16_upload.csv` or "
        "`data/real_S17_upload.csv`. "
        "For best results use real wearable sensor data "
        "(BVP, EDA, ACC) not simulated signals."
    )

    uploaded = st.file_uploader(
        "Choose a CSV file", type=['csv']
    )

    st.warning(
        "⚠️ Note: Synthetically generated signals may not "
        "produce accurate predictions. For best results "
        "use real physiological sensor data from wearable "
        "devices or exported WESAD CSV files (data/real_S16_upload.csv)."
    )

    if uploaded:
        import pandas as pd
        from scipy import signal as scipy_signal

        df = pd.read_csv(uploaded)
        st.success(f"Loaded {len(df)} samples")

        # Show preview
        st.subheader("📊 Data Preview")
        st.dataframe(df.head(10))

        # Show signal plots
        st.subheader("📈 Raw Signals")
        col1, col2 = st.columns(2)

        with col1:
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.plot(df['BVP'].values[:640],
                    color='red', linewidth=0.8)
            ax.set_title('BVP (first 10 seconds)')
            ax.set_xlabel('Sample')
            st.pyplot(fig)
            plt.close()

        with col2:
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.plot(df['EDA'].values[:640],
                    color='blue', linewidth=0.8)
            ax.set_title('EDA (first 10 seconds)')
            ax.set_xlabel('Sample')
            st.pyplot(fig)
            plt.close()

        # Process into windows
        st.subheader("⚡ Processing & Prediction")

        with st.spinner("Processing signal windows..."):
            # Extract signals
            bvp = df['BVP'].values
            eda = df['EDA'].values
            acc_x = df['ACC_x'].values
            acc_y = df['ACC_y'].values
            acc_z = df['ACC_z'].values
            acc_mag = np.sqrt(acc_x**2 + acc_y**2 + acc_z**2)

            # Stack signals
            min_len = min(len(bvp), len(eda), len(acc_mag))
            signals = np.stack([
                bvp[:min_len],
                eda[:min_len],
                acc_mag[:min_len]
            ], axis=1)

            # Load WESAD training statistics for z-score normalization
            train_mean = np.load('data/processed/train_mean.npy')
            train_std  = np.load('data/processed/train_std.npy')

            # Z-score normalize using WESAD training distribution
            for i in range(signals.shape[1]):
                if train_std[i] > 0:
                    signals[:, i] = (
                        (signals[:, i] - train_mean[i]) /
                        train_std[i]
                    )
                # Clip to reasonable range to avoid outliers
                signals[:, i] = np.clip(signals[:, i], -3, 3)

                # Scale to [0,1] range that model expects
                signals[:, i] = (signals[:, i] + 3) / 6

            # Sliding windows
            window_size = 320
            step_size   = 160
            windows = []

            for start in range(
                0, len(signals) - window_size, step_size
            ):
                window = signals[start:start+window_size]
                windows.append(window.T)

            X_upload = np.array(windows, dtype=np.float32)
            st.write(f"Created {len(X_upload)} windows")

        # Adapt and predict
        with st.spinner("Adapting MAML to your data..."):
            # Smarter support set selection:
            # Take baseline from early part (likely resting)
            # Take stress from middle part (likely activity)
            n = len(X_upload)
            baseline_candidates = list(range(0, max(1, n // 4)))
            stress_candidates = list(range(n // 3, min(n, 2 * n // 3)))

            import random
            n_support = 5
            baseline_support = random.sample(
                baseline_candidates,
                min(n_support, len(baseline_candidates))
            )
            stress_support = random.sample(
                stress_candidates,
                min(n_support, len(stress_candidates))
            )

            support_indices = baseline_support + stress_support
            support_X = torch.FloatTensor(X_upload[support_indices])
            support_y = torch.LongTensor(
                [0] * len(baseline_support) + [1] * len(stress_support)
            )

            adapted = maml.inner_loop(support_X, support_y)
            adapted.eval()

            with torch.no_grad():
                outputs = adapted(
                    torch.FloatTensor(X_upload)
                )
                probs = torch.softmax(
                    outputs, dim=1
                ).numpy()
                preds = outputs.argmax(dim=1).numpy()

        # Results
        st.subheader("📈 Results")
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Windows", len(preds))
        col2.metric("Stress Detected",
                    f"{(preds==1).sum()}")
        col3.metric("Baseline Detected",
                    f"{(preds==0).sum()}")

        # Timeline
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(probs[:, 1], color='red',
                linewidth=0.8, alpha=0.7)
        ax.axhline(y=0.5, color='black',
                   linestyle='--', alpha=0.5)
        ax.fill_between(
            range(len(probs)),
            probs[:, 1], 0.5,
            where=probs[:, 1] > 0.5,
            color='red', alpha=0.3,
            label='Stress detected'
        )
        ax.set_title('Stress Probability Over Time')
        ax.set_ylabel('Stress Probability')
        ax.set_xlabel('Window')
        ax.legend()
        st.pyplot(fig)
        plt.close()

        st.success("Analysis complete!")

    else:
        st.info(
            "👆 Upload a CSV file to analyze your "
            "own sensor data."
        )

# ─── Model Performance Section ───────────────────────
st.markdown("---")
st.subheader("📊 Model Performance")

col1, col2, col3, col4 = st.columns(4)
col1.metric("MAML Stress Recall", "93.0%",
            "5-shot adaptation (IMPROVED)")
col2.metric("Stress Recall Improvement", "+78.8%",
            "From 52% to 93%")
col3.metric("Overall Accuracy", "78.0%",
            "Few-shot test set (S16, S17)")
col4.metric("Stress F1-Score", "0.809",
            "Precision-Recall balance")

st.markdown(
    "**Key Finding:** Weighted loss + balanced data training "
    "dramatically improved stress detection. Model now catches 93% "
    "of stress episodes using only 5 examples per class for adaptation."
)

# ─── Footer ──────────────────────────────────────────
st.markdown("---")
st.markdown(
    "Built with PyTorch + MAML | "
    "Dataset: WESAD (15 subjects) | "
    "Evaluation: Leave-One-Out Cross Validation | "
    "Explainability: SHAP"
)