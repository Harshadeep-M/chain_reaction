# CHAIN REACTION

### Predict. Prioritize. Prevent.

An Explainable Machine Failure Prediction and Risk-Based Maintenance Prioritization System.

## Overview

Chain Reaction is a machine learning-based industrial intelligence research prototype that analyzes machine operating conditions, identifies failure risks and prioritizes inspections under limited maintenance resources.

The project combines predictive maintenance, statistical analysis, feature engineering, experimental evaluation and explainable machine learning within an interactive web application.

## Features

- Individual machine failure risk prediction
- Batch CSV-based risk assessment
- Budget-based maintenance prioritization
- Downloadable inspection rankings
- Model performance analytics
- Feature engineering and ablation studies
- Model robustness evaluation
- Permutation and Random Forest feature importance

## Dataset

AI4I 2020 Predictive Maintenance Dataset — UCI Machine Learning Repository.

- Total observations: 10,000
- Training observations: 8,000
- Testing observations: 2,000
- Original input features: 6
- Engineered features: 3

Dataset: https://archive.ics.uci.edu/dataset/601/ai4i

## Model Performance

Final model: Engineered Random Forest

Number of decision trees: 200

Classification threshold: 0.40

| Metric | Result |
|---|---:|
| Accuracy | 99.25% |
| Precision | 94.92% |
| Recall | 82.35% |
| F1-score | 88.19% |
| Average Precision | 86.72% |
| ROC-AUC | 0.9668 |

## Maintenance Prioritization

| Inspection Budget | Failures Captured | Capture Rate | Lift over Random |
|---|---:|---:|---:|
| 5% | 58/68 | 85.29% | 17.06x |
| 10% | 63/68 | 92.65% | 9.26x |
| 20% | 65/68 | 95.59% | 4.78x |

With a 5% inspection budget, the model identified 58 out of 68 failure observations in the held-out test dataset.

## Technology Stack

- Python
- Scikit-learn
- Pandas
- NumPy
- Streamlit
- Plotly
- Joblib
- Google Colab

## Running Locally

Create a virtual environment:

`python -m venv .venv`

Activate the virtual environment on Windows:

`.venv\Scripts\activate`

Install dependencies:

`pip install -r requirements.txt`

Run the application:

`streamlit run app.py`

## Limitations

The system is evaluated using a synthetic predictive maintenance dataset. Its risk scores should not be interpreted as calibrated real-world failure probabilities. Feature importance describes model behavior rather than causal relationships.

The application is an academic research prototype and is not intended to replace professional industrial maintenance or safety systems.

## Academic Information

Course: Essentials of Data Science (CS5113)

Programme: M.Tech — Artificial Intelligence and Data Science

Institution: Mahindra University

## References

- UCI AI4I 2020 Predictive Maintenance Dataset
- Scikit-learn Documentation — https://scikit-learn.org/
- Streamlit Documentation — https://docs.streamlit.io/

---

CHAIN REACTION — Predict. Prioritize. Prevent.