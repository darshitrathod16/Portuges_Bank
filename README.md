# Portuguese Bank Marketing - Term Deposit Prediction

- This project predicts whether a client will subscribe to a term deposit, based on data from a Portuguese bank's telemarketing campaign. It was done as part of my data science internship project (PRCP-1000).

## Problem Statement

- The bank runs phone call campaigns to convince clients to open a term deposit. The goal here is to build a model that can predict, before the call happens, whether a client is likely to say yes. This can help the bank focus their calls on the right people instead of contacting everyone.

## Dataset

- The dataset has around 41,000 records of clients contacted between May 2008 and November 2010. It includes client details (age, job, marital status, education), call information, and some economic indicators like employment rate and consumer price index at that time.

## What I did

- Cleaned the data and checked for duplicates and hidden missing values. (the dataset uses "unknown" instead of blank cells)
- Did EDA to understand which features actually relate to the target.
- Dropped the `duration` column because it causes data leakage (you only know call length after the call is over)
- Created a new feature `was_contacted_before` from the `pdays` column, since most of it was just a placeholder value (999).
- Encoded categorical columns and scaled the numeric ones.
- Used SMOTE on the training data only, since the target is heavily imbalanced. (only about 11% of clients said yes)
- Trained and compared 4 models: Logistic Regression, Random Forest, XGBoost, and Gradient Boosting.
- Tuned the best model using RandomizedSearchCV and checked if it actually improved on the real test data. (it didn't, interestingly)
- Looked at feature importance to see what drives a client to subscribe.

## Results

- Gradient Boosting gave the best overall balance between precision and recall, so it was picked as the final model. It scored an F1 of about 0.47 and ROC-AUC of 0.80 on the test data. Logistic Regression had the highest recall but lots of false positives, and XGBoost had good precision but missed a lot of actual subscribers.

- The most useful features turned out to be `nr.employed` (number of employees in the economy), `campaign` (number of contacts), and `housing_yes`.

## Business takeaway

- The bank could get better results by focusing calls in months that historically convert better (like September, October, and December instead of May), sticking to cellular contact over telephone, and prioritizing clients who responded well to a past campaign.

## Tools used

- Python, Pandas, Matplotlib, Seaborn, Scikit-learn, XGBoost, imbalanced-learn.

## Files

- `Portuges_Bank.ipynb` - full notebook with EDA, feature engineering, modeling, and conclusion.
