
<div align="center">

# EdTech — Course Completion Prediction

### Predictive Analytics for Student Success

A machine learning and statistical analysis case study exploring
student engagement, academic performance and online course completion
through explainable predictive modeling.

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Scikit Learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-FF6600?style=for-the-badge)
![Explainable AI](https://img.shields.io/badge/Explainable_AI-8B5CF6?style=for-the-badge)
![Data Science](https://img.shields.io/badge/Data_Science-059669?style=for-the-badge)

**Predictive Modeling · Statistical Inference · Explainable ML ·
Ensemble Learning**

[Overview](#overview) •
[Architecture](#machine-learning-pipeline) •
[Methodology](#statistical-analysis) •
[Results](#reported-model-performance) •
[Getting Started](#getting-started)

</div>

---

## Overview

Online learning platforms face a significant challenge:
students frequently enroll in courses but fail to complete them.

Understanding the factors associated with course completion can
help educational platforms identify learners who may benefit
from additional guidance and personalized support.

This case study explores the application of statistical inference,
feature engineering, explainable machine learning and ensemble
classification to predict course completion on the Vidya Vigyan
educational platform.

The original project was developed for the Vista 2024 —
Data Beyond Boundaries competition.

Rather than relying on a single classification algorithm, the
methodology combines exploratory analysis with multiple predictive
models to investigate both prediction performance and the
relationships between learner behaviour and academic outcomes.

---

## Problem Statement

Given historical learner engagement, assessment performance
and course progress, predict whether a student is likely
to complete an online course.

The task is formulated as a binary classification problem.

| Class | Interpretation |
| :--- | :--- |
| 0 | Course not completed |
| 1 | Course completed |

The broader objective is to translate predictive insights into
actionable recommendations that could support student retention
and improve learning outcomes.

---

## Key Highlights

| Component | Methodology |
| :--- | :--- |
| Statistical inference | ANOVA, Eta Squared |
| Time-based analysis | Survival Analysis |
| Feature engineering | Interaction and polynomial features |
| Explainable ML | Partial Dependence Plots |
| Feature transformation | Threshold-based binarization |
| Probabilistic modeling | Bernoulli Naive Bayes |
| Tree-based learning | Decision Tree, Random Forest, XGBoost |
| Ensemble learning | Voting, Stacking and Bagging |
| Final model | Stacking with Logistic Regression meta-model |
| Reported accuracy | Approximately 96% |
| Reported F1 score | 0.95 |

The numerical results above are reported by the original project
documentation and have not been independently reproduced here.

---

## Machine Learning Pipeline

```mermaid
flowchart TD
    A[Learner Engagement Dataset] --> B[Exploratory Data Analysis]
    B --> C[Statistical Analysis]
    C --> D[Feature Engineering]
    D --> E[Feature Selection]
    E --> F[Partial Dependence Analysis]
    F --> G[Threshold-Based Binarization]
    E --> H[Baseline ML Models]
    G --> I[Bernoulli Naive Bayes]
    H --> J[Ensemble Learning]
    J --> K[Voting]
    J --> L[Stacking]
    J --> M[Bagging]
    I --> N[Model Evaluation]
    K --> N
    L --> N
    M --> N
    N --> O[Course Completion Predictions]
    O --> P[Student Support Insights]
```

The workflow combines descriptive analysis, statistical reasoning,
predictive modeling and interpretation.

---

## Dataset Description

The dataset contains learner behaviour and academic performance
attributes associated with online course participation.

| Feature | Description |
| :--- | :--- |
| EngagementHours | Time spent engaging with learning materials |
| ContentConsumed | Amount of educational content consumed |
| AssessmentsTaken | Number of assessments attempted |
| PerformanceMetric | Learner performance indicator |
| ProgressPercentage | Recorded course progress |
| AccessMode | Method of accessing the platform |
| LearningPathwayType | Type of learning pathway |

The target variable represents course completion.

### Data Privacy

The original dataset is excluded from this repository because
redistribution permissions have not been independently verified.

Authorized users must obtain the dataset separately.

Student-level information should not be publicly redistributed
without appropriate permission and privacy safeguards.

---

## Exploratory Data Analysis

Exploratory Data Analysis investigates the structure,
distribution and relationships within the dataset.

The original methodology includes:

- Descriptive statistical summaries.
- Feature distribution analysis.
- Joint and contour plots.
- Stacked histograms.
- Correlation matrix visualization.
- Conditional probability heatmaps.
- Comparisons between course completion groups.

The purpose of EDA is to identify potentially informative
variables, nonlinear relationships and redundant features
before model development.

---

## Statistical Analysis

### 1. Analysis of Variance — ANOVA

ANOVA evaluates whether differences between group means
are statistically meaningful.

In this case study, it is used to investigate differences
in learner attributes across course completion groups.

The F-statistic is defined as:

$$
F = \frac{MS_{\mathrm{between}}}
{MS_{\mathrm{within}}}
$$

Where:

- MS between represents variation between groups.
- MS within represents variation within groups.

A larger F-statistic may indicate stronger differences
between the group means, subject to statistical assumptions.

### 2. Eta Squared — Effect Size

Statistical significance alone does not establish the
practical importance of a feature.

Eta squared measures the proportion of total variation
associated with group membership.

$$
\eta^2 =
\frac{SS_{\mathrm{between}}}
{SS_{\mathrm{total}}}
$$

The original methodology uses effect-size analysis to
support feature relevance assessment.

### 3. Survival Analysis

Survival analysis examines the relationship between
engagement duration and course completion behaviour.

The survival function is commonly represented as:

$$
S(t) = P(T > t)
$$

The original analysis investigates engagement-time patterns
and their association with course completion.

Any interpretation depends on the definition of the event,
observation window and treatment of censored observations.

---

## Feature Engineering

Feature engineering transforms individual learner attributes
into composite variables that may capture interactions between
engagement and academic performance.

| Engineered Feature | Definition |
| :--- | :--- |
| InvolvementMetric | ContentConsumed × AssessmentsTaken |
| ExamProficiencyIndex | AssessmentsTaken × PerformanceMetric |
| AcademicAchievementFactor | PerformanceMetric × ProgressPercentage |
| StudyDedicationIndex | ProgressPercentage × EngagementHours |
| EngagementIndex | AssessmentsTaken × ProgressPercentage |

Additional transformations explored include:

- Square root transformations.
- Squared features.
- Cubic features.
- Feature scaling.
- Interaction terms.
- Correlation-based feature selection.

These transformations aim to represent relationships that may
not be captured by individual variables alone.

---

## Explainable Machine Learning

### Partial Dependence Plots

Partial Dependence Plots, or PDPs, estimate how a trained
model's predictions change as a particular feature varies,
averaging over the remaining features.

For a selected feature subset:

$$
PD(x_s) =
\frac{1}{n}
\sum_{i=1}^{n}
f(x_s,x_c^{(i)})
$$

PDPs provide insight into the behaviour of a predictive model
and can help identify ranges where predicted outcomes change.

### Threshold-Based Binarization

The original approach uses PDP-derived thresholds to convert
continuous features into binary representations.

For a feature x and threshold t:

$$
z = \mathbb{1}(x \geq t)
$$

This representation simplifies the feature space into
interpretable states such as:

- Higher versus lower engagement.
- Higher versus lower assessment participation.
- Higher versus lower academic performance.

Thresholds should be selected using training data only
to avoid leaking information from evaluation data.

PDP-derived associations should not be interpreted as
causal effects without further evidence.

---

## Bernoulli Naive Bayes

Bernoulli Naive Bayes is a probabilistic classification
algorithm designed for binary-valued features.

The model estimates the probability of a class given
a collection of binary feature observations.

$$
P(y \mid x)
\propto
P(y)
\prod_{j=1}^{d}
P(x_j \mid y)
$$

The original case study applies Bernoulli Naive Bayes
to the thresholded feature representation.

This provides an interesting comparison between simplified,
interpretable probabilistic models and more complex
nonlinear machine learning architectures.

---

## Model Development

Multiple machine learning algorithms are considered to
investigate different approaches to classification.

| Algorithm | Modeling Approach |
| :--- | :--- |
| Logistic Regression | Linear probabilistic classification |
| Decision Tree | Rule-based classification |
| Random Forest | Bagged decision trees |
| XGBoost | Gradient-boosted decision trees |
| Support Vector Machine | Maximum-margin classification |
| Gaussian Naive Bayes | Probabilistic classification |
| Bernoulli Naive Bayes | Binary-feature classification |
| Artificial Neural Network | Nonlinear representation learning |

Comparing different model families helps identify the
trade-offs between interpretability, predictive capacity
and computational complexity.

---

## Ensemble Learning

Ensemble learning combines multiple estimators to produce
a final prediction.

The original case study explores three approaches.

### Voting

A voting ensemble combines the predictions of multiple
classifiers using their class decisions or probabilities.

### Bagging

Bagging uses estimators trained on sampled subsets of the
training data and aggregates their predictions.

### Stacking

Stacking uses the outputs of multiple base estimators as
inputs to a second-level model.

The original final approach uses Logistic Regression
as the meta-model.

```mermaid
flowchart TD
    A[Engineered Features] --> B[Decision Tree]
    A --> C[Random Forest]
    A --> D[XGBoost]
    B --> E[Base Model Predictions]
    C --> E
    D --> E
    E --> F[Logistic Regression Meta-Model]
    F --> G[Final Completion Prediction]
```

This diagram illustrates the ensemble concept described
for the project. The exact estimator configuration
requires verification against the original notebook.

A rigorous stacking implementation should generate
out-of-fold predictions for meta-model training.

---

## Reported Model Performance

The original project documentation reports:

| Evaluation Metric | Reported Result |
| :--- | ---: |
| Final stacking classifier accuracy | ~96% |
| F1 score | 0.95 |

These are reference results from the original project
and not independently reproduced benchmarks.

### Accuracy

$$
Accuracy =
\frac{TP+TN}{TP+TN+FP+FN}
$$

### Precision

$$
Precision = \frac{TP}{TP+FP}
$$

### Recall

$$
Recall = \frac{TP}{TP+FN}
$$

### F1 Score

$$
F_1 =
2 \cdot
\frac{Precision \cdot Recall}
{Precision+Recall}
$$

For educational decision-making, accuracy alone may be
insufficient.

Recall, precision, calibration and subgroup-level performance
are important when predictions are used to identify learners
who may require additional support.

---

## Educational Insights

The original analysis reports associations between
course completion and the following learner attributes:

| Attribute | Reported Observation |
| :--- | :--- |
| Engagement hours | Higher completion associated with engagement above 35 hours |
| Content consumption | Relevant range reported between 7 and 10 units |
| Assessment participation | Higher completion associated with more than 4 assessments |
| Performance metric | Higher completion associated with performance above 75% |

These observations are dataset-specific and should not
be treated as universally valid intervention thresholds.

The original analysis also reports that extended engagement
does not always guarantee course completion.

---

## Practical Applications

Potential applications of educational predictive analytics include:

- Identifying learners who may benefit from additional support.
- Monitoring engagement and learning progress.
- Investigating factors associated with course withdrawal.
- Designing personalized learning recommendations.
- Evaluating student retention strategies.
- Improving the timing of supportive interventions.

Predictions should support educators and learners,
rather than replace human judgment.

---

## Technology Stack

| Layer | Technology |
| :--- | :--- |
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Statistical Analysis | ANOVA, Effect Size, Survival Analysis |
| Machine Learning | Scikit-learn |
| Gradient Boosting | XGBoost |
| Explainability | Partial Dependence Plots |
| Ensemble Learning | Voting, Stacking, Bagging |
| Experimentation | Jupyter Notebook |
| Version Control | Git |

---

## Repository Structure

```text
EdTech-Case-Study/
│
├── Jupyter_notebook_sub.ipynb
│   └── Statistical analysis and ML experimentation
│
├── .gitignore
└── README.md
```

The dataset is intentionally excluded pending confirmation
of redistribution permissions.

---

## Getting Started

### Prerequisites

- Python 3
- pip
- Git
- Jupyter Notebook
- Authorized access to the original dataset

### 1. Download the repository

```bash
git clone https://github.com/Raja-bibla/-EdTech-Case-Study.git
cd ./-EdTech-Case-Study
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install the main libraries

```bash
python -m pip install numpy pandas matplotlib seaborn scikit-learn xgboost jupyter
```

Additional dependencies may be required by individual
notebook cells.

### 4. Prepare the dataset

Obtain an authorized copy of the dataset and place it in
the project directory as:

```text
vidya_vigyan_data.csv
```

Do not commit confidential or unauthorized datasets
to a public repository.

### 5. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open:

```text
Jupyter_notebook_sub.ipynb
```

Review the dependencies and execute the appropriate cells.

The environment and notebook execution have not been
independently validated for this imported repository.

---

## Research Limitations

- The reported benchmark requires independent reproduction.
- Dataset-specific thresholds may not generalize across platforms.
- Feature engineering and threshold selection must avoid
  information leakage.
- ProgressPercentage may introduce target leakage if measured
  after or near the course completion outcome.
- Model performance should be tested using appropriate
  temporal or student-level splits.
- Statistical associations do not establish causality.
- Predictive accuracy does not guarantee fairness.
- Production deployment requires ongoing monitoring and
  appropriate privacy safeguards.

---

## Responsible AI in Education

Educational machine learning systems may influence decisions
that affect individual learners.

A responsible implementation should prioritize:

- Student privacy and data minimization.
- Fairness across relevant learner groups.
- Transparent and explainable predictions.
- Appropriate human oversight.
- Supportive rather than punitive interventions.
- Independent evaluation of predictive performance.

The system should be treated as a decision-support tool,
not as an automatic judgment of a student's abilities
or future potential.

---

## Future Roadmap

- [ ] Independently reproduce the reported benchmarks.
- [ ] Create a leakage-safe preprocessing pipeline.
- [ ] Add stratified and temporal cross-validation.
- [ ] Evaluate model calibration and Brier scores.
- [ ] Introduce SHAP-based feature explanations.
- [ ] Compare PDP thresholds with alternative methods.
- [ ] Perform subgroup fairness analysis.
- [ ] Add Precision-Recall and ROC curves.
- [ ] Develop early-stage course dropout prediction.
- [ ] Build an interactive analytics dashboard.
- [ ] Create automated training and evaluation pipelines.
- [ ] Introduce model drift monitoring.

---

## Original Project and Attribution

This repository contains an imported implementation of the
course completion prediction case study originally developed
for Vista 2024 — Data Beyond Boundaries.

Original project:

[Analysing Course Completion for Vidya Vigyan](https://github.com/SKed72274/Analysing-Course-Completion-for-Vidya-Vigyan)

Original experimental notebook:

[Kaggle Notebook](https://www.kaggle.com/code/subhashreekedia/notebookc6cfa13a52)

Credit for the original implementation, methodology and
experimental results belongs to the original developers.

Reuse and redistribution are subject to the original
copyright holders' permissions and applicable dataset terms.

---

<div align="center">

### Transforming Educational Data into Actionable Learning Insights

**Machine Learning · Data Science · Explainable AI · Educational Analytics**

</div>
