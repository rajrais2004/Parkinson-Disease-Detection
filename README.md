# Parkinson's Disease Detection using Explainable Hybrid Machine Learning

<div align="center">

### An Interpretable Machine Learning Framework for Early Parkinson's Disease Detection using Biomedical Voice Analysis

---

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-Enabled-success)
![SHAP](https://img.shields.io/badge/Explainability-SHAP-red)
![LIME](https://img.shields.io/badge/Explainability-LIME-yellow)
![License](https://img.shields.io/badge/License-MIT-green)

**Author:** Raj Rai

B.Tech Computer Science & Engineering

Indian Institute of Information Technology (IIIT), Bhopal

</div>

---

# Abstract

Parkinson's Disease (PD) is a progressive neurodegenerative disorder that affects millions of people worldwide. Clinical diagnosis often depends on neurological examinations and the observation of motor symptoms, many of which become prominent only after substantial neuronal degeneration has already occurred.

Recent biomedical research has demonstrated that Parkinson's disease also affects speech production, introducing measurable variations in vocal characteristics such as jitter, shimmer, harmonicity, nonlinear dynamics, and frequency perturbations. These subtle voice biomarkers create an opportunity for developing non-invasive, low-cost, and computationally efficient screening systems capable of assisting clinicians during the early stages of diagnosis.

This project presents an end-to-end machine learning framework for Parkinson's disease detection using biomedical voice recordings. Unlike traditional classification pipelines that rely on a single learning algorithm, this work systematically investigates multiple preprocessing techniques, feature engineering strategies, statistical validation methods, explainability tools, and supervised learning models before proposing a customized hybrid similarity-based classifier.

The proposed workflow combines statistical preprocessing, feature importance estimation, class imbalance handling, extensive comparative evaluation, and Explainable Artificial Intelligence (XAI) to build an interpretable diagnostic pipeline suitable for healthcare-oriented machine learning applications.

Rather than treating machine learning as a black-box prediction task, this project emphasizes transparency, reproducibility, statistical rigor, and model interpretability through SHAP and LIME explanations.

---

# Motivation

Parkinson's disease currently has no definitive cure, making early diagnosis one of the most important factors influencing treatment planning and quality of life.

Speech impairment is one of the earliest observable symptoms of Parkinson's disease. Because voice recordings are inexpensive to obtain and completely non-invasive, they represent a promising source of information for automated diagnosis.

Traditional diagnostic systems frequently encounter several practical challenges:

- High-dimensional biomedical feature spaces
- Noisy clinical measurements
- Class imbalance
- Feature redundancy
- Limited interpretability of machine learning predictions

This project aims to address these challenges by integrating statistical preprocessing, intelligent feature weighting, hybrid similarity computation, ensemble learning, and Explainable AI into one unified diagnostic framework.

---

# Objectives

The primary objectives of this work are:

- Develop an accurate machine learning pipeline for Parkinson's disease detection using biomedical voice features.
- Investigate multiple preprocessing techniques to improve model robustness.
- Handle dataset imbalance using BorderlineSMOTE.
- Identify statistically important voice biomarkers using feature selection methods.
- Compare multiple supervised machine learning algorithms under identical evaluation settings.
- Design a customized Hybrid KNN classifier capable of improving neighborhood similarity estimation.
- Interpret prediction decisions using Explainable AI techniques.
- Build a reproducible machine learning workflow suitable for academic research and healthcare applications.

---

# Repository Overview

This repository contains the complete implementation of an interpretable Parkinson's disease detection framework developed using Python and Scikit-Learn.

The project includes:

- Exploratory Data Analysis (EDA)
- Statistical normality testing
- Data preprocessing
- Feature engineering
- Feature selection
- Class imbalance handling
- Traditional machine learning models
- Proposed Hybrid KNN model
- Bayesian hyperparameter optimization
- Ensemble learning
- Model calibration
- Explainability using SHAP and LIME
- Statistical comparison of models

The notebook is designed to demonstrate not only predictive performance but also the reasoning behind every modeling decision.

---

# Dataset

The experiments are conducted using the **UCI Parkinson's Disease Dataset**, a widely used benchmark dataset for machine learning research in neurological disorder detection.

The dataset consists of biomedical voice measurements collected from both healthy individuals and patients diagnosed with Parkinson's disease.

Each observation represents a single voice recording characterized by multiple acoustic measurements including perturbation measures, nonlinear dynamic parameters, harmonicity measures, and frequency-related characteristics.

Typical feature categories include:

- Fundamental frequency measurements
- Jitter metrics
- Shimmer metrics
- Harmonic-to-noise ratio
- Noise-to-harmonic ratio
- Recurrence Period Density Entropy (RPDE)
- Detrended Fluctuation Analysis (DFA)
- Pitch Period Entropy (PPE)
- Nonlinear complexity measurements

The target variable indicates whether the individual has Parkinson's disease.

---

# Overall Project Workflow

```text
                    Biomedical Voice Dataset
                              │
                              ▼
                  Exploratory Data Analysis
                              │
                              ▼
                Statistical Normality Testing
                   (Shapiro-Wilk Test)
                              │
                              ▼
             Yeo-Johnson Power Transformation
                              │
                              ▼
                  Train-Test Data Split
                              │
                              ▼
              BorderlineSMOTE Oversampling
                              │
                              ▼
            Feature Selection & Weight Estimation
            (ANOVA + Mutual Information)
                              │
                              ▼
      Machine Learning Model Development & Evaluation
                              │
      ┌─────────────┬──────────────┬──────────────┐
      ▼             ▼              ▼              ▼
 Logistic      Decision Tree      SVM      Random Forest
 Regression
      │
      ▼
 XGBoost + Bayesian Optimization
      │
      ▼
 Stacking Classifier
      │
      ▼
 Proposed Hybrid KNN
      │
      ▼
 SHAP + LIME Explainability
      │
      ▼
 Final Comparative Evaluation
```

---

# Key Contributions

The major contributions of this project include:

- Comprehensive preprocessing pipeline specifically designed for biomedical voice data.
- Statistical validation of feature distributions prior to model development.
- Integration of BorderlineSMOTE for handling class imbalance.
- Comparison of several supervised learning algorithms under a unified evaluation framework.
- Development of a customized Hybrid KNN similarity metric.
- Incorporation of Explainable AI for transparent prediction analysis.
- Comparative evaluation using multiple classification metrics and visualization techniques.

---
# Methodology

The proposed framework follows a systematic machine learning pipeline designed specifically for biomedical voice data. Each stage of the workflow addresses a practical challenge encountered in healthcare datasets, including noisy measurements, feature redundancy, class imbalance, and model interpretability.

The complete methodology consists of the following stages:

1. Exploratory Data Analysis
2. Statistical Validation
3. Data Preprocessing
4. Feature Engineering
5. Class Imbalance Handling
6. Feature Selection
7. Machine Learning Model Development
8. Hyperparameter Optimization
9. Explainable AI
10. Comparative Performance Evaluation

Each stage contributes to improving either predictive performance, robustness, or interpretability.

---

# Exploratory Data Analysis (EDA)

Before developing predictive models, an extensive exploratory analysis was performed to understand the statistical characteristics of the dataset.

The analysis focused on:

- Distribution of Parkinson's and Healthy samples
- Missing value inspection
- Feature distributions
- Outlier detection
- Correlation between biomedical voice features
- Target class distribution
- Pairwise feature relationships
- Statistical summary of numerical variables

Understanding these characteristics provides valuable insight into feature behavior before applying machine learning algorithms.

The notebook includes multiple visualizations to inspect feature distributions and identify potential preprocessing requirements.

---

# Statistical Normality Testing

Many biomedical voice measurements exhibit highly skewed distributions.

Since several machine learning algorithms are sensitive to feature distributions, statistical normality testing was performed before preprocessing.

The **Shapiro-Wilk Test** was used to evaluate whether each numerical feature follows a normal distribution.

For every feature:

- Null Hypothesis (H₀): Data follows a normal distribution.
- Alternative Hypothesis (H₁): Data is not normally distributed.

Features failing the normality assumption were transformed during preprocessing to improve statistical stability.

This step ensures that feature engineering decisions are guided by statistical evidence rather than assumptions.

---

# Data Preprocessing

Healthcare datasets often contain features with widely varying scales and non-normal distributions.

To reduce distributional skewness while preserving relationships among observations, the project applies the **Yeo–Johnson Power Transformation**.

Unlike logarithmic transformations, Yeo–Johnson supports both positive and negative values, making it particularly suitable for biomedical datasets.

Benefits include:

- Reduced skewness
- Improved feature symmetry
- Stabilized variance
- Better suitability for distance-based learning algorithms

The transformed dataset provides a stronger foundation for downstream machine learning models.

---

# Train-Test Split

After preprocessing, the dataset is partitioned into training and testing subsets.

The separation ensures that all model evaluation is performed on unseen samples, providing an unbiased estimate of predictive performance.

The training dataset is exclusively used for:

- Model fitting
- Hyperparameter optimization
- Feature engineering
- Cross-validation

The testing dataset remains isolated until final evaluation.

This methodology minimizes information leakage and improves experimental reliability.

---

# Handling Class Imbalance

Medical datasets frequently contain unequal numbers of healthy and diseased samples.

Training directly on imbalanced data can bias classifiers toward the majority class, reducing sensitivity to Parkinson's cases.

To address this issue, the project employs **BorderlineSMOTE**.

Unlike conventional SMOTE, BorderlineSMOTE generates synthetic samples only near decision boundaries where misclassification is most likely.

Advantages include:

- Better minority class representation
- Improved decision boundaries
- Reduced overfitting
- Higher sensitivity for Parkinson's detection

This preprocessing step improves classifier robustness while preserving meaningful data structure.

---

# Feature Engineering

Not every biomedical voice measurement contributes equally to Parkinson's disease prediction.

Using all available variables without considering their predictive relevance can increase noise and reduce model performance.

To address this issue, statistical feature importance is estimated using two complementary approaches:

## ANOVA F-Test

The Analysis of Variance (ANOVA) measures how effectively each feature separates Parkinson's and healthy subjects.

Features exhibiting larger between-class variance relative to within-class variance receive higher importance scores.

These scores identify variables with strong discriminative power.

---

## Mutual Information

While ANOVA primarily captures linear relationships, biomedical datasets often contain nonlinear dependencies.

Mutual Information measures the reduction in uncertainty about the target variable after observing a feature.

Unlike correlation-based measures, Mutual Information can identify complex nonlinear interactions.

---

## Combined Feature Weighting Strategy

Rather than relying exclusively on a single importance metric, this project combines information obtained from both ANOVA and Mutual Information.

This hybrid weighting strategy allows the proposed classifier to simultaneously capture:

- Statistical discrimination
- Nonlinear dependency
- Feature relevance
- Robust similarity estimation

The resulting feature weights play an essential role in the proposed Hybrid KNN algorithm.

---

# Feature Selection

High-dimensional datasets often contain redundant or weakly informative variables.

Feature selection improves both computational efficiency and predictive performance by eliminating unnecessary dimensions.

The notebook applies statistical feature selection techniques to retain the most informative biomedical voice features prior to model development.

Benefits include:

- Reduced overfitting
- Improved generalization
- Faster training
- Better interpretability

---

# Proposed Hybrid KNN Algorithm

One of the primary research contributions of this project is the development of a customized Hybrid KNN classifier.

Traditional KNN relies exclusively on Euclidean distance.

Although simple and intuitive, Euclidean distance treats every feature equally and often struggles with noisy biomedical datasets containing heterogeneous feature distributions.

To overcome these limitations, this work introduces a hybrid similarity metric that integrates multiple complementary distance measures.

The proposed similarity function consists of three major components:

### 1. Weighted Euclidean Distance

Instead of assigning equal importance to every feature, Euclidean distance is weighted using the feature importance estimates obtained from:

- ANOVA
- Mutual Information

Consequently, clinically informative voice biomarkers contribute more strongly during neighborhood selection.

---

### 2. Cosine Similarity Component

Cosine similarity captures similarity in the overall direction of feature vectors rather than absolute magnitude.

This enables the classifier to recognize patients exhibiting similar speech patterns even when numerical feature values differ.

---

### 3. Weighted Manhattan Distance

The Manhattan distance component provides robustness against noisy biomedical measurements.

Its linear distance formulation reduces sensitivity to large feature deviations and complements Euclidean similarity.

---

The integration of these three similarity measures enables the classifier to balance:

- Statistical feature importance
- Geometric distance
- Pattern similarity
- Noise robustness

This hybrid formulation represents the central methodological contribution of the project.

---

# Machine Learning Models Evaluated

To comprehensively evaluate the effectiveness of the proposed framework, multiple supervised machine learning algorithms were implemented and compared under identical preprocessing and evaluation settings. Each model was trained on the transformed dataset after handling class imbalance and feature engineering, ensuring a fair comparison across different learning paradigms.

The evaluated models include:

- Decision Tree (DT)
- Logistic Regression (LR)
- Random Forest (RF)
- Support Vector Machine (Grid Search)
- Support Vector Machine (RBF Kernel)
- XGBoost (XGB)
- Extra Trees (ET)
- Stacking Ensemble
- UA Ensemble
- Proposed ANOVA–Mutual Information Hybrid KNN

Each model was evaluated using several performance metrics rather than relying solely on classification accuracy, providing a more comprehensive assessment of diagnostic performance.

---

# Model Evaluation Metrics

Medical diagnosis requires balancing multiple aspects of predictive performance. Consequently, each classifier was evaluated using the following metrics:

- **Accuracy** – Overall proportion of correctly classified samples.
- **Precision** – Fraction of predicted Parkinson's cases that are actually positive.
- **Recall (Sensitivity)** – Ability to correctly identify Parkinson's patients.
- **Specificity** – Ability to correctly identify healthy individuals.
- **F1-Score** – Harmonic mean of precision and recall.
- **ROC-AUC** – Overall discriminative capability across different decision thresholds.
- **Matthews Correlation Coefficient (MCC)** – Balanced performance measure suitable for medical datasets.
- **Cohen's Kappa** – Agreement between predicted and true labels beyond chance.
- **Youden's J Statistic** – Combined measure of sensitivity and specificity.
- **Brier Score** – Calibration metric measuring the quality of predicted probabilities.

Using multiple evaluation metrics ensures that models are compared not only based on accuracy but also on reliability, robustness, calibration, and clinical usefulness.

---

# Performance Comparison

The following table summarizes the predictive performance of all evaluated machine learning models.

| Model | Accuracy | Precision | Recall | F1-Score |
|:----------------------------|:--------:|:---------:|:------:|:--------:|
| Random Forest | **98.31%** | 96.77% | **100.00%** | **98.36%** |
| XGBoost | **98.31%** | 96.77% | **100.00%** | **98.36%** |
| Extra Trees | **98.31%** | **100.00%** | 96.67% | 98.31% |
| UA Ensemble | **98.31%** | **100.00%** | 96.67% | 98.31% |
| Stacking Classifier | **98.31%** | 96.77% | **100.00%** | **98.36%** |
| SVM (Grid Search) | 94.92% | **100.00%** | 90.00% | 94.74% |
| Proposed ANOVA–MI Hybrid KNN | 94.92% | **100.00%** | 90.00% | 94.74% |
| SVM (RBF Kernel) | 94.92% | **100.00%** | 90.00% | 94.74% |
| Decision Tree | 91.53% | 93.10% | 90.00% | 91.53% |
| Logistic Regression | 79.66% | 84.62% | 73.33% | 78.57% |

The experimental results indicate that tree-based ensemble methods achieved the highest classification accuracy on the dataset. However, the proposed Hybrid KNN demonstrated a significant improvement over the conventional Euclidean KNN while maintaining strong predictive performance and improved interpretability.

---

# Detailed Evaluation of the Proposed Hybrid KNN

To validate the effectiveness of the proposed similarity metric, a detailed performance analysis was conducted using multiple statistical and clinical evaluation measures.

| Metric | Value |
|---------|------:|
| Accuracy | **94.92%** |
| Precision | **100.00%** |
| Recall (Sensitivity) | **90.00%** |
| Specificity | **100.00%** |
| F1-Score | **94.74%** |
| ROC-AUC | **98.28%** |
| Matthews Correlation Coefficient | **0.9031** |
| Cohen's Kappa | **0.8985** |
| Youden's J Statistic | **0.9000** |
| Brier Score | **0.0344** |

The classifier achieved perfect precision and specificity, indicating that no healthy subjects were incorrectly classified as Parkinson's patients. The ROC-AUC score of **98.28%** further demonstrates excellent class separability, while the low Brier Score indicates well-calibrated prediction probabilities.

---

# Comparison with Conventional Euclidean KNN

A direct comparison was performed to evaluate the impact of incorporating ANOVA and Mutual Information-based feature weighting into the traditional KNN framework.

| Metric | Proposed Hybrid KNN | Euclidean KNN |
|---------|:-------------------:|:-------------:|
| Accuracy | **94.92%** | 89.83% |
| Precision | **100.00%** | **100.00%** |
| Recall | **90.00%** | 80.00% |
| Specificity | **100.00%** | **100.00%** |
| F1-Score | **94.74%** | 88.89% |
| MCC | **0.9031** | 0.8142 |
| Cohen's Kappa | **0.8985** | 0.7973 |
| Youden's J | **0.9000** | 0.8000 |
| ROC-AUC | **98.28%** | 97.99% |
| Brier Score | **0.0344** | 0.0621 |

The proposed Hybrid KNN consistently outperformed the conventional Euclidean KNN across all major evaluation metrics. The largest improvements were observed in Recall, F1-Score, MCC, Cohen's Kappa, and probability calibration, demonstrating the effectiveness of combining ANOVA and Mutual Information for feature-weighted similarity computation.

---

# Cross-Validation Analysis

To evaluate the robustness and generalization capability of the proposed classifier, a 10-fold cross-validation experiment was conducted.

| Model | Mean Accuracy | Standard Deviation | Mean MCC | Minimum Fold | Maximum Fold |
|--------|:-------------:|:------------------:|:--------:|:------------:|:------------:|
| Proposed Hybrid KNN | **94.54%** | **3.83%** | **0.8975** | 89.66% | 100.00% |
| Euclidean KNN | 92.49% | 5.48% | 0.8634 | 82.76% | 100.00% |

The proposed model achieved higher average accuracy with lower variance across folds, indicating more stable and reliable performance than the traditional Euclidean KNN.

---

# Explainable Artificial Intelligence (XAI)

Interpretability is a critical requirement for deploying machine learning systems in healthcare. Beyond predictive performance, this project integrates Explainable Artificial Intelligence (XAI) techniques to provide transparency into model behavior and decision-making.

## SHAP (SHapley Additive exPlanations)

SHAP was employed to analyze the global importance of biomedical voice features. By assigning Shapley values to each feature, SHAP quantifies how individual biomarkers contribute to the model's predictions. This analysis helps identify the most influential voice characteristics associated with Parkinson's disease and improves trust in the diagnostic process.

## LIME (Local Interpretable Model-Agnostic Explanations)

LIME complements SHAP by generating local explanations for individual predictions. It approximates the model's decision boundary around a specific sample, highlighting the features that most strongly influenced the predicted outcome. These patient-specific explanations provide valuable insights into why a particular diagnosis was made.

Together, SHAP and LIME transform the proposed framework from a black-box classifier into an interpretable decision-support system suitable for healthcare applications.

---

# Key Findings

- Achieved **94.92%** accuracy using the proposed ANOVA–Mutual Information Hybrid KNN.
- Improved accuracy from **89.83%** to **94.92%** compared to conventional Euclidean KNN.
- Increased Recall from **80%** to **90%**, reducing false negatives.
- Achieved **100% Precision**, eliminating false-positive Parkinson's predictions on the test dataset.
- Obtained a **ROC-AUC of 98.28%**, indicating excellent discriminative capability.
- Reduced the Brier Score from **0.0621** to **0.0344**, demonstrating improved probability calibration.
- Achieved consistent cross-validation performance with a mean accuracy of **94.54%** and a standard deviation of only **3.83%**.
- Integrated SHAP and LIME to provide both global and local explanations, enhancing transparency and interpretability for healthcare-oriented machine learning.

- # Repository Structure

```
Parkinson-Disease-Detection/
│
├── Parkinson_Disease_Detection.ipynb      # Complete implementation
├── README.md                              # Project documentation
├── requirements.txt                       # Python dependencies
├── LICENSE                                # MIT License
│
├── data/
│   └── parkinsons.csv                     # Voice dataset
│
├── images/
│   ├── workflow.png
│   ├── correlation_heatmap.png
│   ├── shap_summary.png
│   ├── lime_explanation.png
│   ├── roc_curve.png
│   ├── confusion_matrix.png
│   └── feature_importance.png
│
└── results/
    ├── model_comparison.csv
    ├── cross_validation_results.csv
    └── evaluation_metrics.csv
```

---

# Installation

Clone the repository

```bash
git clone https://github.com/rajrais2004/Parkinson-Disease-Detection.git
```

Move into the project directory

```bash
cd Parkinson-Disease-Detection
```

Install the required dependencies

```bash
pip install -r requirements.txt
```

Launch Jupyter Notebook

```bash
jupyter notebook
```

Open

```
Parkinson_Disease_Detection.ipynb
```

and execute all cells sequentially.

---

# Dependencies

The project uses the following Python libraries:

- Python 3.10+
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- SHAP
- LIME
- imbalanced-learn
- SciPy
- Optuna / Bayesian Optimization
- Statsmodels

---

# Workflow

The complete workflow followed in this project is illustrated below.

```
Voice Dataset
        │
        ▼
Exploratory Data Analysis
        │
        ▼
Statistical Normality Testing
        │
        ▼
Yeo–Johnson Transformation
        │
        ▼
Train-Test Split
        │
        ▼
BorderlineSMOTE
        │
        ▼
Feature Selection
        │
        ▼
ANOVA + Mutual Information
        │
        ▼
Hybrid Similarity Function
        │
        ▼
Machine Learning Models
        │
        ▼
Hyperparameter Optimization
        │
        ▼
Performance Evaluation
        │
        ▼
Explainable AI (SHAP + LIME)
```

---

# Project Highlights

✔ Comprehensive exploratory data analysis

✔ Statistical normality testing using the Shapiro–Wilk Test

✔ Yeo–Johnson power transformation for feature normalization

✔ BorderlineSMOTE for class imbalance handling

✔ ANOVA and Mutual Information-based feature weighting

✔ Proposed Hybrid K-Nearest Neighbors classifier

✔ Comparison with nine supervised machine learning algorithms

✔ Bayesian hyperparameter optimization

✔ Ensemble learning (Stacking and UA Ensemble)

✔ Explainable AI using SHAP and LIME

✔ Cross-validation and statistical significance testing

✔ Medical-grade evaluation metrics including MCC, Cohen's Kappa, ROC-AUC, Youden's J, and Brier Score

---

# Future Improvements

Potential extensions of this work include:

- Deep learning models for speech-based Parkinson's detection
- Transformer-based architectures for sequential voice analysis
- Real-time diagnosis using live microphone recordings
- Mobile and web deployment for clinical decision support
- Integration with wearable healthcare devices
- Multi-modal diagnosis using voice, handwriting, and gait analysis
- Federated learning for privacy-preserving healthcare applications

---

# References

- Little, M. A., et al. "Exploiting Nonlinear Recurrence and Fractal Scaling Properties for Voice Disorder Detection." *BioMedical Engineering OnLine*.
- UCI Machine Learning Repository – Parkinson's Disease Dataset.
- Lundberg, S. M., & Lee, S. I. "A Unified Approach to Interpreting Model Predictions." (SHAP)
- Ribeiro, M. T., Singh, S., & Guestrin, C. "Why Should I Trust You?" (LIME)
- Pedregosa et al. "Scikit-learn: Machine Learning in Python."

---

# Author

**Raj Rai**

B.Tech Computer Science and Engineering

Indian Institute of Information Technology (IIIT), Bhopal

- GitHub: https://github.com/rajrais2004
- LinkedIn: https://www.linkedin.com/in/raj-rai-33a3b9287/

---

# License

This project is licensed under the MIT License.

---

# Support

If you found this project helpful, consider giving the repository a ⭐ on GitHub.

Contributions, suggestions, and discussions are always welcome.
