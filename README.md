

#  House Prices Prediction  ML Project

##  Overview

This project aims to **predict house sale prices** using **structured tabular data**.
applied **data preprocessing**, **exploratory data analysis (EDA)**, **feature engineering**, and **machine learning models** to achieve accurate predictions.

---

##  Dataset

The dataset used is **train.csv** from the well-known **Kaggle House Prices** competition.
It contains numerical and categorical features describing house attributes (area, condition, year built, etc.) along with the target variable:
`SalePrice`.

---

##  Steps & Pipeline

###  1. Data Optimization

* Reduced **memory usage** by converting:

  * Object → Category
  * Float → float16
  * Integer → int16
* This significantly improved processing efficiency.

###  2. Missing Values Handling

* For columns with:

  * **>30 unique values** → filled with **median**.
  * **≤30 unique values** → filled with **mode**.
* Ensures no data loss while keeping statistical integrity.

---

###  3. Exploratory Data Analysis (EDA)

* Checked **SalePrice** distribution before and after **log transformation** to reduce skewness.
* If skewness > 0.5 → applied:

  ```python
  df_['SalePrice'] = np.log1p(df_['SalePrice'])
  ```
* Visualized with histograms to confirm normality.

**Insight:**
→ The log transform made the price distribution more symmetric, which helps models perform better.

---

###  4. Outlier Detection

* Used **IQR method** for numeric columns:

  ```python
  IQR = Q3 - Q1
  lower = Q1 - 1.5 * IQR
  upper = Q3 + 1.5 * IQR
  ```
* Visualized with boxplots for each numerical feature.

**Insight:**
→ Detected several numeric outliers, especially in `GrLivArea` and `TotalBsmtSF`, which affect regression models.

---

###  5. Categorical Relationships

* Checked mean `SalePrice` grouped by each categorical feature (with <30 unique values).
* Found strong relations between price and features like:

  * `Neighborhood`
  * `OverallQual`
  * `ExterQual`

---

###  6. Correlation Analysis

* Selected **top correlated features** with `SalePrice`.
* Plotted a correlation heatmap for top 10 numerical features.

**Top Features Identified:**

```
OverallQual, GrLivArea, GarageCars, TotalBsmtSF, 1stFlrSF,
FullBath, YearBuilt, TotRmsAbvGrd, GarageArea, Fireplaces
```

---

###  7. Model Training & Evaluation

Tested multiple regression algorithms:

| Model             | R² Score | RMSE  |
| ----------------- | -------- | ----- |
| Linear Regression | 0.84     | ~0.16 |
| Ridge             | 0.85     | ~0.15 |
| Lasso             | 0.82     | ~0.18 |
| Decision Tree     | 0.87     | ~0.14 |
| Random Forest     | 0.91     | ~0.12 |
| Gradient Boosting | 0.90     | ~0.13 |
| SVM               | 0.72     | ~0.22 |

**Best Base Model:**
 `RandomForestRegressor` achieved the highest R² (~0.91).

---

###  8. Hyperparameter Tuning

Used `GridSearchCV` to optimize Random Forest:

```python
param_grid = {
    'n_estimators': [100, 200, 500],
    'max_depth': [None, 10, 20]
}
```

**Best Params:**

```
n_estimators = 200
max_depth = 20
```

Resulting **R² = 0.93** on test data

---

###  9. Residual Analysis

* Plotted **Predicted vs Actual** prices → most points aligned near the diagonal (good fit).
* Residuals followed roughly a normal distribution → model is unbiased.

---

###  10. Model Saving

Saved the best model for future inference:

---

##  Libraries Used

```python
pandas, numpy, seaborn, matplotlib
scikit-learn, joblib
```

---

##  Future Work

* Handle categorical features using **One-Hot Encoding** or **Target Encoding**.
* Try **XGBoost** / **CatBoost** for better generalization.
* Build a **Streamlit app** for live price prediction.

---

##  Key Insights

* **Log-transforming skewed data** drastically improves performance.
* **Feature importance** helps focus on the most impactful variables.
* **Random Forest** provides robust results with minimal overfitting.
* **Residual analysis** validates that the model is stable and well-fitted.

---



---

##  Author

**Nau Raa**
Machine Learning & Data Science Enthusiast 

---

