# AI-Based Hiring Prediction System

A machine learning project that predicts recruiter hiring decisions using structured candidate data and text-based features extracted from resumes.

---

## Overview

This notebook walks through the complete ML pipeline — from raw data loading to a deployable prediction function — using a dataset of 1,000 candidate resumes. The target variable is **Recruiter Decision** (Hire / Reject).

---

## Dataset

| Property | Details |
|---|---|
| Records | 1,000 candidates |
| Features | 11 columns (pre-cleaning) |
| Target | `Recruiter Decision` (Hire = 1, Reject = 0) |

**Feature types:**
- **Numerical:** Experience (Years), Salary Expectation ($), Projects Count, AI Score (0–100)
- **Categorical:** Skills, Education, Certifications, Job Role
- **Text:** Name (dropped), Resume_ID (dropped)

---

## Project Structure

The notebook is organized into 14 sequential tasks:

| Task | Description |
|---|---|
| 1 | Load and understand the dataset |
| 2 | Basic data inspection |
| 3 | Data cleaning and preprocessing |
| 4 | Text feature engineering |
| 5 | Convert text to numerical features (TF-IDF) |
| 6 | Encode categorical variables |
| 7 | Feature and target separation |
| 8 | Train–test split (80/20) |
| 9 | Feature scaling (StandardScaler) |
| 10 | Model training |
| 11 | Model evaluation and comparison |
| 12 | Pipeline and GridSearchCV (advanced) |
| 13 | Build hiring prediction function |
| 14 | Final conclusion |

---

## Models Trained

Four classifiers were trained and compared:

- Logistic Regression
- Random Forest
- Support Vector Machine (SVM)
- K-Nearest Neighbors (KNN, k=5)

All four models achieved **100% accuracy** on the test set, suggesting the dataset is highly structured and linearly separable.

The final production model is an **SVM** tuned via GridSearchCV with the best parameters:
- `C = 10`
- `kernel = linear`

---

## Key Techniques

**Text Processing**
- Skills, Certifications, and Job Role are concatenated into a `combined_text` field
- Text is lowercased and stripped of special characters
- TF-IDF vectorization converts text into a 27-feature numerical matrix

**Preprocessing Pipeline**
- `ColumnTransformer` handles TF-IDF (text), StandardScaler (numerical), and passthrough (encoded categorical) in a single step
- `Pipeline` + `GridSearchCV` (5-fold CV) used for hyperparameter tuning

---

## Prediction Function

The `predict_hiring()` function accepts candidate details and returns a hiring decision with probability:

```python
result = predict_hiring(
    skills="Python Machine Learning Data Analysis",
    experience=3,
    education="MBA",
    certifications="AWS Certified",
    job_role="Data Scientist",
    projects_count=5,
    salary_expectation=60000,
    ai_score=85
)
# Output: {'Prediction': 'Hire', 'Probability of Hiring': 1.0}
```

---

## Requirements

```
pandas
numpy
scikit-learn
matplotlib
seaborn
scipy
```

Install with:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn scipy
```

---

## Usage

1. Place the dataset CSV at the path specified in the notebook (`AI-Based Hiring Prediction System.csv`).
2. Run all cells sequentially — later tasks depend on objects created in earlier ones.
3. Use `predict_hiring()` (Task 13) to score new candidates after the pipeline is trained.

---

## Notes

- The 100% accuracy across all models may indicate data leakage or an overly clean/synthetic dataset. Validate on real-world data before production use.
- The `clean_text()` function must be defined (Task 13, Cell 104) before calling `predict_hiring()`.
- Unseen education values at inference time fall back to the training data mode.
