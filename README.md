# Portuguese Bank Marketing - Term Deposit Prediction

- This project predicts whether a client will subscribe to a term deposit, based on data from a Portuguese bank's telemarketing campaign. It was done as part of my data science internship project (PRCP-1000).

## Problem Statement

- The bank calls clients to convince them to open a term deposit, but most of these calls end with a "no". The goal here is to build a model that can predict, before the call happens, whether a client is likely to say yes, find out which factors drive that decision, and suggest how the marketing team can improve their campaigns.

## Dataset

- The dataset has 41,188 clients and 20 input features, with `y` (subscribed or not) as the target. The clients were contacted between May 2008 and November 2010. The features cover client details (age, job, education), call details (month, day, contact type), previous campaign results, and some economic indicators like the Euribor rate and number of employees.
- After removing 12 duplicate rows, 41,176 rows were left for modeling.
- Source: [UCI Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing) (`bank-additional-full.csv`).

## What I did

- Removed the duplicate rows and checked for missing values. (`isnull()` showed zero, but the dataset uses the word "unknown" instead of blank cells, and `default` had about 21% unknowns, so I kept "unknown" as its own category)
- Did EDA to understand which features relate to the target. (`poutcome`, `month`, and `contact` stood out early)
- Dropped the `duration` column because it causes data leakage. (the call length is only known after the call is over)
- Created a new feature `was_contacted_before` from `pdays`, because about 96% of it was just the placeholder value 999, then dropped `pdays`.
- One-hot encoded the categorical columns, which took the feature count from 19 to 52.
- Split the data 80/20 with stratify, then scaled it with StandardScaler.
- Used SMOTE on the training data only, because only about 11% of clients said yes. This was done after scaling, and the test set was left untouched.
- Trained and compared 4 models: Logistic Regression, Random Forest, XGBoost, and Gradient Boosting.
- Tuned Gradient Boosting using RandomizedSearchCV and checked it on the real test data. (it did not improve F1, interestingly)
- Looked at feature importance from the final model to see what drives a subscription.
- Saved the final model, the scaler, and the column list with joblib.

## Results

- Since the target is imbalanced, accuracy alone is misleading, so these scores are for the "yes" class on the test set.

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| **Gradient Boosting (Baseline)** | **0.509** | **0.439** | **0.471** | **0.801** |
| Logistic Regression | 0.347 | 0.661 | 0.455 | 0.798 |
| Gradient Boosting (Tuned) | 0.590 | 0.352 | 0.440 | 0.808 |
| XGBoost | 0.587 | 0.323 | 0.417 | 0.793 |
| Random Forest | 0.497 | 0.352 | 0.412 | 0.777 |

- Gradient Boosting (Baseline) was picked as the final model because it had the best balance between precision and recall, so it has the highest F1. Logistic Regression caught the most real subscribers (recall 0.66) but had many false alarms, and XGBoost had good precision but missed a lot of actual subscribers.
- The tuned model looked great during cross-validation (F1 0.905), but that score was measured on SMOTE-balanced data. On the real test set its F1 dropped from 0.471 to 0.440, even though its ROC-AUC went slightly up (0.808). So I kept the baseline model.
- The most useful features turned out to be `nr.employed` (number of employees, an economic indicator), `campaign` (number of contacts), and `housing_yes`. `euribor3m` ranked low even though it correlates with the target, most likely because it is highly correlated with `nr.employed`.

![Model Comparison](images/model_comparison.png)
![Feature Importance](images/feature_importance.png)

### Does `duration` really leak?

- To check this, I trained the same Gradient Boosting model on the same train and test split, once with `duration` and once without it.

| Version | ROC-AUC |
|---|---|
| With `duration` | 0.945 |
| Without `duration` | 0.801 |

- The gap is 0.145. The score with `duration` looks great, but it can't be used in real life because the call length is not known before the call. So the column was removed.

## Business takeaway

- The bank can get better results by focusing calls on months that convert better (like September, October, and December instead of May, which had the most calls but the lowest yes rate), using cellular contact instead of telephone, and prioritizing clients whose previous campaign was a success, since they said yes about 65% of the time. Calling the same client again and again also did not help, so repeated contacts should be reduced.

## Using the saved model

```python
import joblib

model = joblib.load('Portuges_Bank_Telemarketing.pkl')
scaler = joblib.load('scaler.pkl')
columns = joblib.load('model_columns.pkl')

# new_data must be cleaned and encoded the same way as in the notebook
prediction = model.predict(scaler.transform(new_data[columns]))
```

- The result is 1 for "will subscribe" and 0 for "will not subscribe".
- New data needs the same steps as the notebook before it goes into the model: create `was_contacted_before`, drop `duration` and `pdays`, and one-hot encode with `drop_first=True`.

## Tools used

- Python, Pandas, Matplotlib, Seaborn, Scikit-learn, XGBoost, imbalanced-learn, joblib.

## Files

- `Portuges_Bank.ipynb` - full notebook with EDA, preprocessing, modeling, tuning, leakage test, and conclusion.
- `Portuges_Bank_Telemarketing.pkl` - saved final model (baseline Gradient Boosting).
- `scaler.pkl` - saved scaler, needed before the model.
- `model_columns.pkl` - saved list of the 52 columns the model expects.
- `bank-additional-full.csv` - dataset (or see the source link above).
- `images/` - charts used in this README.
