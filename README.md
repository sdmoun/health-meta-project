# Few-Shot Multimodal Health Monitoring using Meta-Learning

## Project Overview
A personalized stress detection system that adapts to new users using only a few labeled examples, built using MAML.

## Problem
Traditional health monitoring systems require large amounts of labeled data per user.
- Privacy constraints
- High annotation costs
- Individual physiological differences

## Solution
MAML meta-learning that adapts to a new user using only 5 labeled examples per class.

## Dataset
WESAD (Wearable Stress and Affect Detection)
- 15 subjects
- Wrist sensors: BVP, EDA, ACC, TEMP
- Task: binary stress detection

## Results
| Method | Accuracy | Data per new user |
|--------|----------|-------------------|
| Random | 50.0% | 0 examples |
| Standard CNN | 76.7% | All training data |
| MAML average | 77.5% | 10 examples only |
| MAML best | 88.0% | 10 examples only |

## Key Findings
1. MAML matches CNN performance using dramatically less data
2. EDA is the most important stress indicator (SHAP)
3. Perfect baseline detection, moderate stress detection

## Future Work
- Real device integration
- Additional modalities (voice, smartphone)
- Streamlit demo interface

## References
Schmidt et al. WESAD. ICMI 2018.
Finn et al. MAML. ICML 2017.
