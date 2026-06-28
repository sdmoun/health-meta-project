# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A personalized stress detection system that adapts to new users from only a few labeled examples, using Model-Agnostic Meta-Learning (MAML) on the WESAD wearable sensor dataset (BVP, EDA, ACC from a wrist device). See README.md for the full writeup, results table, and references — this file only covers what's needed to work in the code.

## Setup & Commands

No `requirements.txt` is populated and there is no test suite or linter configured in this repo. Dependencies are installed manually:

```bash
python -m venv health_meta_env
health_meta_env\Scripts\activate
pip install torch torchvision torchaudio
pip install numpy pandas matplotlib seaborn scikit-learn shap
pip install streamlit jupyter
```

Run the Streamlit demo app:
```bash
streamlit run app.py
```

There is no CLI entry point for training — training is driven from notebooks that call into `src/`. Order matters because each stage depends on artifacts from the previous one:
1. `notebooks/01_data_exploration .ipynb` — inspect raw WESAD `.pkl` files (note the literal space in the filename)
2. preprocessing — produces `data/processed/{X,y,subjects}.npy` via `src/data/preprocessor.py`
3. baseline CNN training — via `src/training/trainer.py`
4. MAML meta-training — via `src/training/meta_trainer.py`
5. `notebooks/loocv_evaluation.ipynb` — leave-one-subject-out cross-validation
6. `notebooks/evaluation_explainability.ipynb` — SHAP signal importance
7. `notebooks/simulate_data.ipynb` — generates `data/simulated_user*.csv` used by the app's upload mode

## Architecture

**Data flow:** raw WESAD `.pkl` per subject → resampled/normalized/windowed `.npy` arrays → episodic sampling per subject → CNN or MAML model → metrics/SHAP.

- `src/data/loader.py` — `load_subject`/`load_all_subjects` read each subject's `<SID>.pkl` (pickled dict with `signal.wrist.{BVP,EDA,ACC}` and `label`), pickled with `encoding='latin1'` (Python 2 pickle compat).
- `src/data/preprocessor.py` — `process_subject` resamples BVP/EDA/ACC-magnitude to a common 64Hz, aligns labels, min-max normalizes per-channel, then slides a window (default `window_size=320`, `step_size=160`) over the signal. Each window's label is the majority label in that window; windows whose majority label isn't baseline(1) or stress(2) are dropped, and the remainder is remapped baseline→0, stress→1. Output arrays are `X: (N, 3, 320)` float32 (channel order is always BVP, EDA, ACC-magnitude), `y: (N,)` int64, `subjects: (N,)` int64 (parsed from the subject folder name, e.g. `S10`→`10`). `process_all_subjects` concatenates across subjects and saves to `data/processed/`.
- `src/data/episode_sampler.py` — for MAML, `sample_episode` draws a support set (`n_support` per class) and query set (`n_query` per class) for one subject; `get_episodes` repeats this across a list of subjects to build a batch of episodes for one meta-training step.
- `src/models/cnn1d.py` — `CNN1D`: 3-block 1D conv classifier (3→32→64→128 channels, BatchNorm+ReLU+pooling each block, AdaptiveAvgPool then a small FC head). Takes `(batch, 3, 320)`, outputs 2 class logits (baseline/stress). This is both the standalone baseline model and the base learner wrapped by MAML.
- `src/models/maml_model.py` — `MAML` wraps a `CNN1D` (or compatible model) instance. `inner_loop` deep-copies the model and performs `inner_steps` SGD updates on a support set (class-weighted `CrossEntropyLoss`, default weights `[1.0, 1.8]` to counter stress-class imbalance), returning a per-subject adapted model without touching the meta-parameters. `outer_loop` runs `inner_loop` per episode, evaluates the adapted model on that episode's query set, averages query loss across episodes, and backprops into the *original* model's Adam optimizer (first-order/non-differentiable-inner-loop MAML — the inner loop's `deepcopy` + separate `SGD` means inner-loop gradients don't flow back through the outer update). `evaluate` adapts to held-out subjects' support sets and predicts on their query sets — this is the few-shot evaluation path used throughout.
- `src/training/trainer.py` — standard supervised training loop for `CNN1D` alone (no meta-learning). Hardcodes the train/test subject split (train: subjects 2–15 excluding 12; test: 16–17) and saves to `results/models/cnn1d_baseline.pth`. Path `../results/models/...` is relative to wherever the notebook/script is run from, not repo root — be careful with cwd when invoking this from a different location.
- `src/training/meta_trainer.py` — the MAML training loop: per epoch, samples a fresh batch of episodes from `train_subjects` via `episode_sampler.get_episodes`, does one `MAML.outer_loop` step, then evaluates few-shot performance on `test_subjects` via `MAML.evaluate`. Saves to `results/models/maml_model.pth`.
- `src/evaluation/metrics.py` — thin wrappers around sklearn (`accuracy_score`, weighted `f1_score`, `confusion_matrix`); `print_report` labels classes as `Baseline`/`Stress`.
- `src/evaluation/explainability.py` — SHAP `DeepExplainer` over a trained `CNN1D`; `signal_importance` reduces SHAP values to one importance score per input channel (BVP/EDA/ACC) for a given class index, `plot_importance` renders/saves the bar chart used in `results/plots/`.
- `app.py` — Streamlit demo. Loads `results/models/maml_model.pth` into a `CNN1D`+`MAML` wrapper (cached via `@st.cache`, an older Streamlit API). Two modes: "Demo Mode" runs the full pipeline live on WESAD test subjects S16/S17 (load → preprocess → sample support set from the subject's own data → `maml.inner_loop` adapt → predict on all windows); "Upload Your Data" expects a CSV with `BVP, EDA, ACC_x, ACC_y, ACC_z` columns, reimplements windowing/normalization inline (does not call `src/data/preprocessor.py`), and uses the *first 10 windows* as a hardcoded 5/5 support set. The SHAP bar chart in Demo Mode is hardcoded (precomputed values), not computed live.

## Conventions / gotchas to know before editing

- Subject splits (train vs. held-out) are hardcoded per-script in `trainer.py` and `meta_trainer.py` rather than centralized — if you change the split, update both.
- Class imbalance (far more baseline than stress windows) is handled via fixed class weights in `MAML.criterion`, not via resampling; the README notes this as an open issue ("Fix class imbalance" in Future Work).
- `data/WESAD/<SID>/` contains both the original Empatica E4 exports (`.pkl`, `*_E4_Data.zip`, per-signal CSVs, `*_respiban.txt`, `*_quest.csv`) and the project's own derived/raw CSVs — `src/data/loader.py` only ever reads the `.pkl`.
- `results/models/*.pth` and `results/plots/*.png` are checked-in artifacts from prior runs; training scripts overwrite them in place.
