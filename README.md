# Credit Risk Prediction Using Machine Learning

## Project Overview

This project uses machine learning to predict whether a loan applicant represents a **Good or Bad credit risk**, using the German Credit Dataset.

The project focuses on cost-sensitive credit scoring, where incorrectly approving a bad-risk applicant is assumed to be five times more expensive than rejecting a good-risk applicant.

Instead of relying only on prediction accuracy, this project investigates how probability thresholds can be adjusted to minimise financial misclassification costs.

## Business Problem

Banks face two major types of classification errors:

- **False Negative (FN):** Predicting a bad-risk applicant as good, potentially resulting in financial losses from loan defaults.
- **False Positive (FP):** Predicting a good-risk applicant as bad, potentially resulting in lost business opportunities.

For this project, the following cost matrix is assumed:

| Classification Error | Cost |
|---|---:|
| False Negative | 5 |
| False Positive | 1 |

The main objective is to minimise total misclassification cost while maintaining a high ability to identify bad-risk applicants.

## Dataset

- **Source:** German Credit Data (UCI Machine Learning Repository)
- **Observations:** 1,000 loan applicants
- **Features:** 20 applicant characteristics
- **Target Variable:** `Risk`
- **Class Distribution:** 700 Good / 300 Bad

The dataset contains information about applicants' credit history, loan purpose, employment, savings, checking accounts, age, loan amount and other financial characteristics.

## Exploratory Data Analysis (EDA)

Exploratory analysis was conducted to understand relationships between applicant characteristics and credit risk.

The analysis included:
- Credit risk distribution.
- Checking account status against credit risk.
- Loan duration across good and bad credit categories.
- Credit amount across good and bad credit categories.

## Methodology

The project followed these steps:

1. Loaded and inspected the German Credit Dataset.
2. Cleaned and prepared the data.
3. Encoded categorical variables using one-hot encoding.
4. Split the data into training (80%) and testing (20%) sets using stratified sampling.
5. Standardised features for Logistic Regression.
6. Trained and compared multiple machine learning models.
7. Evaluated models using classification metrics and ROC-AUC.
8. Conducted probability threshold analysis using a 5:1 cost matrix.
9. Investigated important predictive features using Random Forest feature importance.

## Machine Learning Models

Three classification algorithms were investigated:

- Logistic Regression
- Random Forest Classifier
- Gradient Boosting Classifier

Models were compared using:
- Bad Credit Recall
- Bad Credit Precision
- ROC-AUC Score

Full model comparison results are available in the notebook. Random Forest was selected for threshold analysis as it provided the best balance between Bad Credit Recall and total misclassification cost.

## Cost-Sensitive Analysis

An important part of this project was investigating how different probability thresholds affect financial misclassification costs.

The Random Forest model was used for threshold analysis.

The exploratory results were:

| Metric | Result |
|---|---:|
| Selected Probability Threshold | 0.20 |
| False Positives | 79 |
| False Negatives | 4 |
| Total Misclassification Cost | 99 |
| Bad Credit Recall | 93.3% |

The total cost was calculated using:

**Total Cost = (1 x False Positives) + (5 x False Negatives)**

The threshold of 0.20 produced the lowest observed misclassification cost among the tested thresholds.

*Note: These are exploratory test-set results. A separate validation set should be used for threshold selection before final model evaluation.*

## Feature Importance

Random Forest feature importance was used to identify characteristics that contributed most to the model's predictions.

The top features included:

1. Credit Amount
2. Loan Duration
3. Age
4. Checking Account Status
5. Installment Rate
6. Residence Since
7. Credit History
8. Other Installment Plans
9. Savings
10. Existing Credits

These findings provide insight into the applicant characteristics associated with the model's credit risk predictions. Feature importance indicates predictive contribution, not causation.

## Conclusion

Lowering the threshold to 0.20 increased Bad Credit Recall to 93.3% and minimised total cost to 99, showing that cost-sensitive threshold tuning is more valuable for banks than maximising accuracy alone.

## Technologies and Libraries

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Google Colab

## How to Run the Project

1. Clone or download this repository.
2. Open `Credit_Analysis.ipynb` using Google Colab.
3. Ensure `german.data` is available in the notebook's working directory.
4. Run all notebook cells to reproduce the analysis.

## Project Objectives and Learning Outcomes

This project demonstrates practical experience in:

- Exploratory Data Analysis.
- Data preprocessing and categorical encoding.
- Classification using machine learning.
- Model evaluation and comparison.
- Cost-sensitive decision-making.
- Probability threshold optimisation.
- Feature importance interpretation.
- Translating a business problem into a data science solution.

## Author

**Fika Sibondana**

BSc Applied Statistical Sciences Graduate

GitHub: https://github.com/FikaSibondana
