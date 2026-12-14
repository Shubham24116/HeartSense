# HeartSense – Heart Disease Prediction System

An interactive Machine Learning application that predicts the likelihood of heart disease using patient health parameters.

## Overview

HeartSense is an educational healthcare project built using Python and Streamlit. It demonstrates how Machine Learning can be used to analyse health-related data and perform binary classification.

**Note:** This application is for educational purposes only and is not a medical diagnostic tool.

## Features

- Interactive heart disease assessment.
- Machine Learning-based predictions.
- Guest access and patient login/registration.
- Model insights and performance evaluation.
- Dataset analytics and visualizations.
- Patient assessment history features.

## Technologies Used

- Python
- Streamlit
- Scikit-learn
- Pandas and NumPy
- Matplotlib and Seaborn
- Plotly
- SQLite
- Joblib
- Bcrypt

## Dataset

The project uses the Cleveland Heart Disease dataset from the UCI Machine Learning Repository.

- 303 records
- 13 input features
- Target column: `num`
- Binary classification: 0 = No disease, 1 = Presence of disease (original labels 1–4 mapped to 1)

## Machine Learning Models

Four classification algorithms were evaluated:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. K-Nearest Neighbors (KNN)

**Selected model: Logistic Regression**

It was selected based on the highest mean F1-score in 5-fold cross-validation.

### Cross-validation results

| Model | Mean F1-score |
|---|---:|
| Logistic Regression | 0.8245 |
| K-Nearest Neighbors | 0.7989 |
| Random Forest | 0.7958 |
| Decision Tree | 0.6768 |

### Selected model – Test results

| Metric | Score |
|---|---:|
| Accuracy | 88.52% |
| Precision | 83.87% |
| Recall | 92.86% |
| F1-score | 88.14% |
| ROC-AUC | 96.65% |

These results describe this particular dataset and test split; they do not establish clinical reliability.

## Data Preprocessing

- Missing numerical values handled using median imputation.
- Missing categorical values handled using most-frequent imputation.
- Numerical features scaled using StandardScaler.
- Categorical features encoded using OneHotEncoder.
- Stratified 80:20 train-test split.
- Five-fold stratified cross-validation.

## Project Structure

```text
Heart Disease Prediction/
│
├── app.py
├── auth.py
├── database.py
├── requirements.txt
├── .gitignore
│
├── assets/
├── data/
├── models/
├── notebooks/
├── reports/
├── src/
├── tests/
└── .streamlit/
```

## Installation and Setup

1. Clone the repository:

```bash
git clone https://github.com/Shubham24116/HeartSense.git
```

2. Open the project folder:

```bash
cd HeartSense
```

3. Create a virtual environment:

```bash
python -m venv .venv
```

4. Activate it on Windows:

```bash
.venv\Scripts\activate
```

5. Install dependencies:

```bash
pip install -r requirements.txt
```

6. Run the application:

```bash
streamlit run app.py
```

## Future Improvements

- Further model experimentation and validation.
- Improved explainability of individual predictions.
- Enhanced dashboard and patient experience.
- More extensive testing on independent datasets.

## Disclaimer

HeartSense is an educational Machine Learning project. Its predictions must not be used for medical diagnosis, treatment decisions, or replacement of professional medical advice.

## Application Screenshots

### 1. Welcome Page
![HeartSense Landing Page](screenshots/landing_page.png)

### 2. Dashboard
![HeartSense Dashboard](screenshots/dashboard.png)

### 3. Patient Heart Assessment
![HeartSense Assessment](screenshots/assessment.png)

### 4. Model Insights
![HeartSense Model Insights](screenshots/model_insights.png)
