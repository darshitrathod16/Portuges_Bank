# House Price Prediction

- This project predicts the sale price of a house using size, quality, and location features from the Ames Housing dataset. It was done as part of my data science internship project (PRCP-1020).

## Problem Statement

- People usually price houses based on guesswork, which often leads to overpricing, underpricing, or confusion about the real value. The goal here is to build a model that predicts a fair sale price, find out which features actually drive that price, and help buyers spot good-value homes within their budget.

## Dataset

- The dataset has 1,460 houses and 79 features, with `SalePrice` as the target. The features cover things like lot size, room counts, garage and basement details, build quality, and neighborhood. Two outliers (very large homes sold at unusually low prices) were removed, leaving 1,458 rows for modeling.
- Source: Ames Housing dataset (`data.csv`, add your download link here).

## What I did

- Removed 2 known outliers (very large homes with unusually low prices) before doing anything else.
- Handled missing values carefully. (columns like `PoolQC` and `FireplaceQu` are not really missing, the house just doesn't have that feature, so they were filled with `'None'` instead of the most common value)
- Did EDA to understand which features relate to price. (`OverallQual`, `GrLivArea`, and `Neighborhood` stood out early)
- Noticed that `SalePrice` was right-skewed, so I log-transformed it before training. On the same train-test split, this raised Linear Regression's R² from 0.34 to 0.91.
- One-hot encoded the categorical columns, which took the feature count from 79 to 259.
- Trained and compared 4 models: Linear Regression, Random Forest, Gradient Boosting, and XGBoost. (Ridge and Lasso were also tested as a check on Linear Regression)
- Tuned Random Forest and Gradient Boosting using RandomizedSearchCV.
- Compared train and test R² for the tree-based models to check for overfitting.
- Looked at feature importance from the final model to see what drives price.
- Saved the final model with joblib so it can be reused without retraining.

## Results

| Model | MAE | R² |
|---|---|---|
| **Gradient Boosting (Tuned)** | **14,979** | **0.9220** |
| Gradient Boosting (Baseline) | 15,514 | 0.9171 |
| Linear Regression | 15,549 | 0.9131 |
| Random Forest (Tuned) | 16,471 | 0.8981 |
| Random Forest (Baseline) | 16,601 | 0.8945 |
| XGBoost | 17,742 | 0.8849 |

- Gradient Boosting (Tuned) was picked as the final model because it had the best R², and its train-test R² gap was small (0.0555), so it generalizes well. Lasso Regression came very close and actually had the lowest MAE overall (14,668), but I chose by R². XGBoost overfit the most, with a near-perfect train R² (0.9998) but the lowest test R².

- The most useful features turned out to be `OverallQual`, `GrLivArea`, `YearBuilt`, `GarageArea`, and `TotalBsmtSF`.

![Actual vs Predicted](images/actual_vs_predicted.png)
![Feature Importance](images/feature_importance.png)

## Business takeaway

- The model is most reliable for homes under \$250,000, so that is where its estimates can be trusted the most. For homes above \$300,000 the predictions get less accurate, so those should be treated with more caution. A simple "value score" (quality divided by price) also helps buyers find high-quality homes at a lower cost, mostly in areas like `IDOTRR` and `Edwards`.

## Using the saved model

```python
import joblib
import numpy as np

model = joblib.load('house_price_model.pkl')
columns = joblib.load('model_columns.pkl')

# new_data must have the same columns as `columns`, in the same order
predicted_price = np.expm1(model.predict(new_data[columns]))
```

- The model was trained on log-transformed prices, so `np.expm1()` is needed to get the actual price.

## Tools used

- Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, XGBoost, joblib.

## Files

- `House_Price_Prediction.ipynb` - full notebook with EDA, preprocessing, modeling, tuning, and conclusion.
- `house_price_model.pkl` - saved final model (tuned Gradient Boosting).
- `model_columns.pkl` - saved feature column order, needed to match new data to the model.
- `data.csv` - dataset (or see the source link above).
- `images/` - charts used in this README.
