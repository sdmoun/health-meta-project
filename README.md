# Few-Shot Multimodal Health Monitoring using Meta-Learning

## Project Overview
A personalized stress detection system that adapts to new users
using only a few labeled examples, built using Model-Agnostic
Meta-Learning (MAML) and wearable sensor data.

## Problem
Traditional health monitoring systems require large amounts of
labeled data per user. This is impractical due to:
- Privacy constraints
- High annotation costs
- Individual physiological differences

## Solution
MAML meta-learning that adapts to a new user using only
5 labeled examples per class (10 total).

## Dataset
WESAD (Wearable Stress and Affect Detection)
- 15 subjects
- Wrist sensors: BVP, EDA, ACC, TEMP
- Task: binary stress detection (stress vs baseline)
- 11,032 total windows after preprocessing

## Results (Leave-One-Out Cross Validation — 15 subjects)

| Method | Accuracy | Std | Data per new user |
|--------|----------|-----|-------------------|
| Random | 50.0% | — | 0 examples |
| Standard CNN | 83.5% | ±17.1% | All training data |
| MAML (average) | 83.0% | ±19.0% | 10 examples only |
| MAML (best case) | 88.0% | — | 10 examples only |
| MAML on hardest subject | +31.2% | — | 10 examples only |

## Key Findings
1. MAML matches standard CNN performance using dramatically
   less labeled data per new user
2. MAML shows strongest improvements for subjects where
   baseline CNN struggles most (S10: +31.2%, S17: +22.3%)
3. EDA is the most important stress indicator (SHAP analysis)
4. Perfect baseline detection (100%), moderate stress
   detection (51%) — class imbalance is a known challenge

## Project Structure
- data/ : WESAD raw data and processed windows
- notebooks/ : exploration and experiments (01-07)
- src/data/ : loader, preprocessor, episode sampler
- src/models/ : CNN1D, MAML
- src/training/ : trainer, meta trainer
- src/evaluation/ : metrics, explainability
- results/ : plots and saved models
- app.py : Streamlit interactive demo

## Tech Stack
PyTorch 2.8, NumPy, Pandas, Scipy, Scikit-learn, SHAP,
Streamlit, Jupyter

## How to Run

### Setup
```bash
python -m venv health_meta_env
health_meta_env\Scripts\activate
pip install torch torchvision torchaudio
pip install numpy pandas matplotlib seaborn scikit-learn shap
pip install streamlit jupyter
```

### Run the Demo App
```bash
streamlit run app.py
```

The app provides two modes:
- **Demo Mode:** Test on held-out WESAD subjects (S16, S17)
- **Upload Mode:** Analyze your own sensor data

### Upload Mode

Upload Mode accepts CSV files with columns: `BVP, EDA, ACC_x, ACC_y, ACC_z`

**Important Notes:**
- Best results with real physiological sensor data (Empatica E4, Fitbit, etc.)
- The model was trained using subject-specific preprocessing
- CSV-based uploads may show distribution mismatches
- **For accurate testing, use Demo Mode with WESAD test subjects (S16, S17)**

**Demo Mode (Recommended for Testing):**
- Click "Demo Mode - WESAD Test Subjects"
- Select S16 or S17 (never seen during training)
- Automatic preprocessing using correct WESAD pipeline
- Produces accurate results

**Upload Mode (For Your Own Data):**
- Use real wearable sensor data (not synthetic/simulated)
- Ensure CSV has proper sensor calibration
- Upload your own data for real-world testing

### Run Notebooks in Order
1. 01_data_exploration.ipynb
2. 02_preprocessing.ipynb (handled in src/)
3. 03_baseline_model.ipynb
4. 04_maml_training.ipynb
5. 05_evaluation.ipynb
6. 06_evaluation_explainability.ipynb
7. 07_loocv_evaluation.ipynb

## Future Work
- Real device integration (Empatica E4, Fitbit Sense 2)
- Additional modalities (voice via DAIC-WOZ,
  smartphone behavior via StudentLife)
- Fix class imbalance (oversample stress windows)
- Prototypical Networks comparison
- Online continuous adaptation

## References
Schmidt, P., et al. "Introducing WESAD, a Multimodal Dataset
for Wearable Stress and Affect Detection." ICMI 2018.

Finn, C., et al. "Model-Agnostic Meta-Learning for Fast
Adaptation of Deep Networks." ICML 2017.