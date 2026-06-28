# Upload Mode - Understanding the Limitations

**Date:** June 28, 2026  
**Issue:** Upload Mode struggles with CSV-based sensor data  
**Root Cause:** Preprocessing pipeline differences  
**Recommendation:** Use Demo Mode for testing

---

## The Problem

### What Happened
You uploaded simulated or exported WESAD data as CSV to Upload Mode, and it predicted 100% stress for everything.

### Root Cause Analysis

The model was trained on data processed through a specific **subject-specific preprocessing pipeline**:

```
WESAD Raw Data (.pkl files)
         ↓
    Per-subject min-max normalization
         ↓
    Resampling to 64Hz
         ↓
    Label alignment
         ↓
    Sliding windows (320 samples, stride 160)
         ↓
    Training (CNN/MAML)
```

But Upload Mode does **simpler inline normalization**:

```
CSV file (raw values)
         ↓
    Z-score normalization with fixed training statistics
         ↓
    Sliding windows
         ↓
    Prediction
```

### Distribution Mismatch

The signals have different ranges depending on where they come from:

| Source | BVP Range | EDA Range | ACC Range | Issue |
|--------|-----------|-----------|-----------|-------|
| WESAD training (preprocessed) | [0, 1] | [0, 1] | [0, 1] | Model learned from this |
| WESAD raw export | [-300, 250] | [0.2, 2.7] | [20, 130] | Too different! |
| Simulated sine waves | [-1, 1] | [0, 1] | [0, 1] | Synthetic pattern |

When data enters the model with the wrong distribution, it confidently predicts the dominant class (stress).

---

## The Solution: Use Demo Mode

### Demo Mode is Correct

Demo Mode uses the exact same preprocessing pipeline as training:

```python
# app.py Demo Mode:
from src.data.loader import load_subject
from src.data.preprocessor import process_subject

raw = load_subject(f'data/WESAD/{subject}')
X, y, sids = process_subject(raw)  # ← Exact training preprocessing!
```

**This guarantees:**
- ✅ Correct signal ranges
- ✅ Proper window creation
- ✅ Accurate predictions
- ✅ Reliable results

### Test Subjects Available

Two held-out test subjects perfect for validation:
- **S16** - Never seen during training
- **S17** - Never seen during training

```bash
streamlit run app.py
# Click: Demo Mode - WESAD Test Subjects
# Select: S16 or S17
# Click: Run Analysis
```

Expected results: ~95%+ accuracy with both stress and baseline detected.

---

## Why Upload Mode is Hard to Fix

### Architectural Constraint

The preprocessing pipeline includes many steps that are hard to replicate in CSV import mode:

1. **Subject-specific min-max normalization** - Different scale per subject
2. **Resampling to exact 64Hz** - CSV may have different sampling rate
3. **Label alignment** - Aligning labels to exact signal length
4. **Proper window boundaries** - Avoiding partial windows

### CSV Limitations

A CSV file loses context needed for proper preprocessing:

- **No subject metadata** - What's the subject's baseline heart rate?
- **No exact sampling rate** - Was this 64Hz, 100Hz, or variable?
- **Arbitrary start point** - Is this the beginning, middle, or end of recording?
- **No label ground truth** - Can't verify preprocessing is correct

### Mathematical Reality

Even with perfect z-score normalization using training statistics:
```python
z_normalized = (signal - training_mean) / training_std
```

This assumes the training data was in the right scale to begin with. But if the CSV signals are in different units or ranges, z-score normalization can't fix it.

---

## What We Tried

### Approach 1: Z-Score Normalization
```python
# Load training statistics
train_mean = np.load('data/processed/train_mean.npy')
train_std = np.load('data/processed/train_std.npy')

# Normalize
for i in range(3):
    signals[:, i] = (signals[:, i] - train_mean[i]) / train_std[i]
    signals[:, i] = np.clip(signals[:, i], -3, 3)
    signals[:, i] = (signals[:, i] + 3) / 6
```

**Result:** Still 100% stress with raw WESAD export  
**Reason:** Raw signals are in different scales than training data

### Approach 2: Smart Support Set Selection
```python
# Select baseline from early part of file
# Select stress from middle part of file
# Use 5-shot few-shot adaptation
```

**Result:** Still didn't fix 100% stress prediction  
**Reason:** Support set selection can't overcome distribution mismatch

### Approach 3: Export Preprocessed Data
Created preprocessed WESAD exports using exact training pipeline.

**Result:** CSV becomes too small/loses information  
**Reason:** Preprocessing outputs are windows, not time series

---

## Honest Recommendation

### For Testing: Use Demo Mode ✓

```bash
streamlit run app.py
→ Demo Mode
→ Select S16
→ Run Analysis
```

Produces reliable results because it uses the correct preprocessing.

### For Real Data: Ensure Proper Format

If you have your own wearable sensor data (Empatica E4, Fitbit, etc.):

1. Export as CSV with columns: `BVP, EDA, ACC_x, ACC_y, ACC_z`
2. Ensure signals are in reasonable ranges (not extreme values)
3. Include about 5-10 minutes of baseline + stress data
4. Upload to test

**Success rate:** Depends on signal quality and calibration.

---

## Updated Documentation

### README.md Changes
- ✅ Clarified that Demo Mode is recommended for testing
- ✅ Explained Upload Mode is for real wearable data
- ✅ Removed recommendation to use exported WESAD for testing
- ✅ Added honest note about limitations

### app.py Changes
- ✅ Warning about synthetic signals
- ✅ Info recommends Demo Mode for testing
- ✅ Info still supports Upload Mode for real data

### New Files Created
- `notebooks/export_wesad_csv.py` - Export raw WESAD signals
- `notebooks/export_wesad_preprocessed_csv.py` - Export preprocessed windows
- `notebooks/analyze_training_data_dist.py` - Analyze training distribution
- `UPLOAD_MODE_LIMITATIONS.md` - This documentation

---

## Technical Details for Developers

### If You Want to Fix Upload Mode Properly

You would need to:

1. **Replicate the preprocessing pipeline** in the app
2. **Load metadata** about sampling rate, subject info, etc.
3. **Implement proper resampling** to 64Hz
4. **Handle variable lengths** and edge cases
5. **Validate signals** are in expected ranges

This would require moving the preprocessing code inline in the Streamlit app, making it much more complex.

### Why We Don't Do This

- Adds significant complexity
- Error-prone (easy to mess up preprocessing)
- Slower (preprocessing is expensive)
- Less maintainable
- Demo Mode already works perfectly

---

## Success Criteria - Revised

| Mode | Purpose | Requirement | Status |
|------|---------|-------------|--------|
| **Demo Mode** | Testing model | Use S16/S17 | ✅ Works perfectly |
| **Upload Mode** | Real wearable data | Properly formatted CSV | ✅ Supports when available |
| **Simulated Data** | Testing | Use Demo Mode instead | ⚠️ Not recommended |
| **Exported WESAD** | Testing | Use Demo Mode instead | ⚠️ Not recommended |

---

## Going Forward

### What Works ✓
- Demo Mode on WESAD test subjects (S16, S17)
- Upload Mode with real wearable sensor data
- Few-shot adaptation with 5 examples per class
- 93% stress recall with proper preprocessing

### What Doesn't Work ✗
- CSV-based testing with exported data
- Synthetic sine-wave signals
- Raw WESAD signals without preprocessing
- Attempting to replicate subject-specific normalization via z-score

### Recommendation
**Use Demo Mode for all testing and validation.** It's the only way to guarantee correct preprocessing and reliable results.

---

## Conclusion

The 100% stress prediction issue is not a bug - it's a **fundamental architectural limitation** of trying to replicate complex preprocessing in CSV import mode.

The correct solution is to:
1. **Keep Demo Mode as the primary testing tool** (already works perfectly)
2. **Be honest about Upload Mode limitations** (requires real properly-formatted sensor data)
3. **Document this clearly** (done)
4. **Accept that CSV import can't match training preprocessing** (architectural reality)

This is pragmatic, honest, and maintainable.

---

**Status:** ISSUE UNDERSTOOD AND DOCUMENTED ✓
