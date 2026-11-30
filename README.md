# CHAIN REACTION

### Predict. Prioritize. Prevent.

An Explainable Machine Failure Prediction and Risk-Based Maintenance Prioritization System.

## Project Overview

Chain Reaction is a machine learning-based industrial intelligence research prototype that analyzes machine operating conditions, identifies failure risks and prioritizes inspections under limited maintenance resources.

The project integrates statistical analysis, exploratory data analysis, feature engineering, machine learning, experimental evaluation and explainability within an interactive web application.

## Problem Statement

Traditional maintenance strategies may lead to unnecessary inspections or unexpected machine failures. When maintenance resources are limited, identifying high-risk machines becomes particularly important.

Chain Reaction addresses this problem by predicting machine failure risk and ranking observations according to their predicted risk scores.

## Project Objectives

- Analyze machine operating conditions associated with failure.
- Perform exploratory data analysis and statistical hypothesis testing.
- Compare baseline and machine learning classification models.
- Evaluate the impact of feature engineering.
- Optimize the classification threshold.
- Prioritize maintenance inspections under limited budgets.
- Interpret model behavior using feature importance.
- Evaluate model robustness using an ordered data split.

## Live Application

[Launch Chain Reaction](https://chainreaction-mst3kpkmjudjvavuhnyjef.streamlit.app/)

## Dataset

The project uses the AI4I 2020 Predictive Maintenance Dataset from the UCI Machine Learning Repository.

[Original Dataset](https://archive.ics.uci.edu/dataset/601/ai4i)

| Property | Value |
|---|---:|
| Total observations | 10,000 |
| Training observations | 8,000 |
| Testing observations | 2,000 |
| Original input features | 6 |
| Engineered features | 3 |
| Target variable | Machine failure |

The dataset is synthetic and represents industrial machine operating conditions.

### Input Features

- Product type
- Air temperature
- Process temperature
- Rotational speed
- Torque
- Tool wear

The target variable indicates whether a machine failure occurred.

## Research Notebook

The complete experimental workflow is available in the Jupyter notebook.

[View Research Notebook](notebooks/Chain_Reaction.ipynb)

[Open in Google Colab](https://colab.research.google.com/drive/14tDY4nZJPrFPUtosZtuLTdP42N_61nx3?usp=sharing)

The notebook includes data inspection, preprocessing, exploratory analysis, statistical testing, model training, evaluation, feature engineering and model export.

## Final Project Report

The complete academic project report includes the literature review, statistical analysis, methodology, experiments, results, limitations and application demonstration.

[View Final Project Report (PDF)](docs/Chain_Reaction_EDS_Final.pdf)

## Methodology

### 1. Data Preprocessing

- Missing value and duplicate checks.
- Data type inspection.
- Target class distribution analysis.
- Selection of features available before failure.
- Stratified 80:20 train-test split.
- Standardization of numerical features.
- One-hot encoding of categorical features.

### 2. Exploratory Data Analysis

Exploratory analysis examines the distribution of machine failures and differences in operating conditions between normal and failed observations.

The analysis includes class distribution visualizations and box plots of numerical features.

### 3. Statistical Analysis

The Mann–Whitney U test is used to examine differences in numerical operating conditions between normal and failed observations.

Multiple-testing correction is applied to account for testing several features.

### 4. Model Development

The following models are evaluated:

- Dummy Classifier — majority-class baseline.
- Logistic Regression.
- Random Forest.
- Random Forest with engineered features.

Five-fold stratified cross-validation is used to compare models on the training dataset.

### 5. Feature Engineering

Three additional features are derived from the original operating conditions:

| Feature | Calculation |
|---|---|
| Temperature Difference | Process temperature − Air temperature |
| Mechanical Power | Torque × Rotational speed × 2π / 60 |
| Wear Torque Interaction | Tool wear × Torque |

An ablation study compares the original and engineered Random Forest models.

### 6. Threshold Optimization

Out-of-fold predictions from the training dataset are used to evaluate different classification thresholds.

The selected classification threshold for the final model is 0.40.

### 7. Model Evaluation

The final model is evaluated using a held-out test dataset.

Evaluation metrics include accuracy, precision, recall, F1-score, average precision, ROC-AUC and the confusion matrix.

### 8. Explainability and Robustness

Random Forest feature importance and permutation importance are used to examine model behavior.

An additional ordered-split experiment evaluates performance when training on earlier observations and testing on later observations.

## Experimental Results

### Final Model

- Model: Engineered Random Forest
- Number of decision trees: 200
- Classification threshold: 0.40

| Metric | Result |
|---|---:|
| Accuracy | 99.25% |
| Precision | 94.92% |
| Recall | 82.35% |
| F1-score | 88.19% |
| Average Precision | 86.72% |
| ROC-AUC | 0.9668 |

### Confusion Matrix

| Actual / Predicted | Normal | Failure |
|---|---:|---:|
| Normal | 1929 | 3 |
| Failure | 12 | 56 |

The final model correctly identifies 56 out of 68 failure observations at the selected classification threshold.

[Confusion Matrix Visualization](assets/final_confusion_matrix.png)

### Model Comparison and Ablation Study

- [Baseline Model Comparison](assets/model_comparison.png)
- [Feature Engineering Ablation Study](assets/ablation_study.png)
- [Classification Threshold Analysis](assets/threshold_analysis.png)
- [Engineered Model Threshold Analysis](assets/engineered_threshold_analysis.png)
- [Precision-Recall Curve](assets/precision_recall_curve.png)

## Risk-Based Maintenance Prioritization

Machine observations are ranked according to their predicted failure risk scores. The highest-ranked observations are selected according to the available inspection budget.

| Inspection Budget | Failures Captured | Capture Rate | Lift over Random |
|---|---:|---:|---:|
| 5% | 58/68 | 85.29% | 17.06x |
| 10% | 63/68 | 92.65% | 9.26x |
| 20% | 65/68 | 95.59% | 4.78x |

With a 5% inspection budget, the model captures 58 out of 68 failure observations in the held-out test dataset.

This demonstrates the potential of risk-based prioritization compared with random inspection.

[Maintenance Prioritization Visualization](assets/maintenance_prioritization.png)

[Maintenance Results CSV](assets/maintenance_results.csv)

## Model Explainability

The project uses two approaches to examine feature importance:

- Random Forest impurity-based feature importance.
- Permutation importance using average precision.

Rotational speed, torque and mechanical power are among the important features identified by the Random Forest model.

[Random Forest Feature Importance](assets/feature_importance.png)

[Permutation Importance](assets/permutation_importance.png)

## Robustness Analysis

An ordered-split experiment is conducted to evaluate model robustness.

| Metric | Random Stratified Split | Ordered Split |
|---|---:|---:|
| Accuracy | 99.25% | 99.45% |
| Precision | 94.92% | 100.00% |
| Recall | 82.35% | 71.79% |
| F1-score | 88.19% | 83.58% |
| Average Precision | 86.72% | 76.92% |
| ROC-AUC | 0.9668 | 0.9410 |

Although accuracy remains high, the decrease in recall and average precision indicates that performance is sensitive to the evaluation strategy.

[Robustness Analysis Visualization](assets/robustness_analysis.png)

## Key Findings

- Accuracy alone is insufficient for evaluating imbalanced machine failure data.
- The engineered Random Forest achieves an F1-score of 88.19% on the held-out stratified test dataset.
- Risk-based inspection prioritization captures approximately 85.29% of failure observations using a 5% inspection budget.
- Feature importance analysis provides insights into the operating conditions influencing model predictions.
- Ordered-split evaluation highlights the importance of assessing model robustness beyond random train-test splits.

## Application Features

- Individual machine failure risk prediction.
- Batch CSV-based risk assessment.
- Budget-based maintenance prioritization.
- Downloadable inspection rankings.
- Model performance analytics.
- Feature engineering and ablation studies.
- Model robustness evaluation.
- Feature importance visualizations.

## Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- SciPy
- Statsmodels
- Matplotlib
- Seaborn
- Streamlit
- Plotly
- Joblib
- Google Colab

## Repository Structure

| File or Directory | Description |
|---|---|
| app.py | Streamlit web application |
| predictor.py | Prediction utilities |
| test_model.py | Model testing script |
| chain_reaction_model.joblib | Trained machine learning model |
| model_metadata.json | Model configuration and experimental results |
| requirements.txt | Application dependencies |
| notebooks/ | Complete research and training notebook |
| assets/ | Experimental graphs and result tables |
| .streamlit/ | Streamlit configuration |
| README.md | Project documentation |
| docs/ | Final academic project report |
| notebooks/ai4i2020.csv | Original research dataset |
| notebooks/requirements-research.txt | Research notebook dependencies |

## Running the Application Locally

### Step 1: Clone the repository

`git clone https://github.com/Harshadeep-M/chain_reaction.git`

`cd chain_reaction`

### Step 2: Create a virtual environment

`python -m venv .venv`

### Step 3: Activate the virtual environment

Windows:

`.venv\Scripts\activate`

Linux or macOS:

`source .venv/bin/activate`

### Step 4: Install dependencies

`pip install -r requirements.txt`

### Step 5: Run the application

`streamlit run app.py`

## Reproducing the Research Experiments

The original dataset, research notebook and research dependencies are available in the notebooks directory.

### Using Jupyter Notebook

1. Clone the repository.
2. Navigate to the notebooks directory.
3. Install the research dependencies:

   `python -m pip install -r requirements-research.txt`

4. Launch the notebook:

   `jupyter notebook Chain_Reaction.ipynb`

5. Execute all notebook cells sequentially.

### Using Google Colab

1. [Open the research notebook](https://colab.research.google.com/drive/14tDY4nZJPrFPUtosZtuLTdP42N_61nx3?usp=sharing).
2. Upload [ai4i2020.csv](notebooks/ai4i2020.csv) to the Colab working directory.
3. Install any missing research dependencies.
4. Execute all notebook cells sequentially.

The notebook generates experimental results, visualizations, trained model files and model metadata.

The original dataset is available from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/601/ai4i).
## Project Demonstration Video

The demonstration video link will be added before the final project submission.

## Limitations

- The system is evaluated using a synthetic predictive maintenance dataset.
- Predicted risk scores should not be interpreted as calibrated real-world failure probabilities.
- Feature importance describes model behavior rather than causal relationships.
- Performance on real industrial equipment requires additional validation.
- The application is an academic research prototype and is not intended to replace professional industrial maintenance or safety systems.

## Academic Information

**Course:** Essentials of Data Science (CS5113)

**Programme:** M.Tech — Artificial Intelligence and Data Science

**Institution:** Mahindra University

## References

- [UCI AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i)
- [Scikit-learn Documentation](https://scikit-learn.org/)
- [SciPy Documentation](https://docs.scipy.org/doc/scipy/)
- [Statsmodels Documentation](https://www.statsmodels.org/)
- [Streamlit Documentation](https://docs.streamlit.io/)

---

CHAIN REACTION — Predict. Prioritize. Prevent.