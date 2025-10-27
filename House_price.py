import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler ,RobustScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_squared_error


df = pd.read_csv(r'E:\Rev-DataScience\AI-ML\MLProjects_Structured_Data\train.csv', encoding='latin')
df_=df.copy()
'''
#Info
print(df_.head(10))
print(df_.describe())
print(df_.shape)
'''
#===============================================
#-- Optimization --
#===============================================

print(df_.memory_usage(deep=True))

#for object data

for col in df_:
    if df_[col].dtype == 'object':
        df_[col]=df_[col].astype('category')

#for float numbers

for col in df_:
    if str(df_[col].dtype).startswith('float'):
        df_[col]= df_[col].astype('float16')


#for integer numbers

for col in df_:
    if str(df_[col].dtype).startswith('int') :
        df_[col]=df_[col].astype('int16')


print(df_.memory_usage(deep=True))

#================================================ 
#-- Missing Values --
#================================================
#print(df_.isnull().sum())
for col in df_:
    if df_[col].nunique() >30:
        df_[col]=df_[col].fillna(df_[col].median())
    else:
        df_[col]= df_[col].fillna(df_[col].mode()[0])

#print(df_.isnull().sum())

# EDA (Exploratory Data Analysis)
#===============================================
plt.figure(figsize=(8,5))
sns.histplot(df_['SalePrice'], kde=True)
plt.title('SalePrice Distribution (Before Transform)')
plt.show()

# Check skew
print(f"Skewness before log: {df_['SalePrice'].skew():.2f}")

# Log transform if needed
if df_['SalePrice'].skew() > 0.5:
    df_['SalePrice'] = np.log1p(df_['SalePrice'])
    print("Applied log transform to SalePrice ")

plt.figure(figsize=(8,5))
sns.histplot(df_['SalePrice'], kde=True, color='orange')
plt.title('SalePrice Distribution (After Transform)')
plt.show()


#================================================ 
# -- Outliers --
#================================================ 

def find_outliers(series):
    Q1=series.quantile(0.25)
    Q3=series.quantile(0.75) 
    IQR= Q3 - Q1
    lower= Q1 - 1.5 * IQR
    upper= Q3 + 1.5 * IQR
     
    return series[(series < lower ) | (series > upper )]


for col in df_:
   if df_[col].dtypes in ['int16','float16']:
      print(f" Outliers in {col} => {find_outliers(df_[col]).shape[0]}")
   
      plt.boxplot(df_[col])
      plt.title(f"Outliers in {col}")
      plt.show()




for col in df_:
    if (df_[col].dtype == 'object' or str(df_[col].dtype).startswith('category')) and (df_[col].nunique() <30):
       print(f'-- Relation Sale Price with {col}=>\n{df_.groupby(col)['SalePrice'].mean()}')
       print('--------Seperate--------') 
    

# simple cleanup
df['SalePrice'] = pd.to_numeric(df['SalePrice'], errors='coerce')
df = df.dropna(subset=['SalePrice']).copy()

#  choose numeric features only for a first pass
nums = df.select_dtypes(include=[np.number]).columns.tolist()
nums.remove('SalePrice')  # remove target

# fill nulls with median (for numeric)
for c in nums:
    df[c] = df[c].fillna(df[c].median())

# quick corr check
print(df[nums + ['SalePrice']].corr()['SalePrice'].sort_values(ascending=False).head(20))


#================================================
# -- Features Selection
#================================================


#  train RF on numeric only to get importances
X = df[nums].values
y = df['SalePrice'].values
rf = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
rf.fit(X, y)
importances = pd.Series(rf.feature_importances_, index=nums).sort_values(ascending=False)
print(importances.head(20))

#  plot top features
top = importances.head(10).index.tolist()
plt.figure(figsize=(8,6))
sns.barplot(x=importances.head(10).values, y=importances.head(10).index)
plt.show()
#================================================
#-- Relations Visualize --
#================================================


#  analyze top feature relationships 
for feat in top:
    plt.figure(figsize=(6,4))
    if df[feat].nunique() > 20:
        # numeric continuous -> scatter
        plt.scatter(df[feat], df['SalePrice'], alpha=0.4)
        plt.title(f'{feat} vs SalePrice (scatter)')
    else:
        # categorical or small unique -> boxplot
        sns.boxplot(x=df[feat], y=df['SalePrice'])
        plt.title(f'{feat} vs SalePrice (box)')
    plt.show()

    

X_train, X_test, y_train, y_test = train_test_split(
    df[top], df['SalePrice'], test_size=0.2, random_state=42)

#================================================
#-- scaling --
#================================================


scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


#================================================
#-- Models --
#================================================


models = {
    'Linear': LinearRegression(),
    'Ridge': Ridge(),
    'Lasso': Lasso(),
    'DecisionTree': DecisionTreeRegressor(random_state=42),
    'RandomForest': RandomForestRegressor(random_state=42),
    'GBM': GradientBoostingRegressor(random_state=42),
    'SVM': SVR(kernel='rbf',gamma='scale')
}


results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    r2 = r2_score(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    results.append({'Model': name, 'R2': r2, 'RMSE': rmse})

results_df = pd.DataFrame(results).sort_values(by='R2', ascending=False)
print(results_df)

#================================================
#-- Fixing Model -- Risdual Analysis 
#================================================

best_model = RandomForestRegressor(random_state=42)
best_model.fit(X_train, y_train)
preds = best_model.predict(X_test)

plt.figure(figsize=(6,6))
plt.scatter(y_test, preds, alpha=0.5)
plt.xlabel('True SalePrice')
plt.ylabel('Predicted SalePrice')
plt.title('Predicted vs True Prices')
plt.show()

# Residual Plot

residuals = y_test - preds
plt.figure(figsize=(6,4))
sns.histplot(residuals, kde=True)
plt.title('Residuals Distribution')
plt.show()


#================================================
#-- Tunning --
#================================================
param_grid = {'n_estimators':[100,200,500], 'max_depth':[None,10,20]}
grid = GridSearchCV(RandomForestRegressor(random_state=42), param_grid, cv=5)
grid.fit(X_train, y_train)
print(grid.best_params_)

best_rf = grid.best_estimator_
preds_best = best_rf.predict(X_test)
print(f"Best RF R2: {r2_score(y_test, preds_best):.3f}")

plt.figure(figsize=(10,8))
sns.heatmap(df[top + ['SalePrice']].corr(), annot=True, cmap='coolwarm')
plt.title('Top Features Correlation')
plt.show()

#Saving the model

joblib.dump(best_rf, 'best_model.pkl')

