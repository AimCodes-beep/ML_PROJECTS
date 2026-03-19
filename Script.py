# %% [markdown]
# SIMPLE LINEAR REGRESSION PROJECT
# 

# %%
import pandas as pd 
import numpy as np 
import seaborn as sns 
import matplotlib.pyplot as plt 
import scipy as sc 

# %%
df=pd.read_csv('Housing.csv')
df

# %% [markdown]
# EXPLORATORY DATA ANALYSIS (EDA)

# %%
df.shape

# %%
df.columns

# %%
df.info() #INFORMATION OF THE DATASET

# %%
df.describe() #STATISTICS

# %%
df.isnull().sum()

# %%
dup=df.duplicated() #DUPLICATES 
df[dup].shape[0]

# %%
sns.countplot(x=df['parking'],color='brown')

# %%
sns.countplot(x=df['basement'],color='brown')

# %%
sns.histplot(x=df['price'],color='brown',kde=True)
plt.title("PROBABILITY DISTRIBUTION")

# %%
sns.histplot(x=df['area'],color='brown',kde=True)

# %%
df.dtypes

# %%
sns.scatterplot(x=df['area'],y=df['price'],color='brown')

# %%
sns.countplot(x=df['furnishingstatus'],color='brown')

# %%
sns.histplot(x=df['bathrooms'],color='brown',kde=True)

# %%
sns.kdeplot(x=df['bathrooms'])

# %%
nums=df.select_dtypes(np.number).columns.to_list()
nums

# %%
sns.histplot(x=df['stories'],color='brown',kde=True)

# %%
plt.figure(figsize=(10,10))
for i in nums:
    sns.boxplot(x=df[i],color='brown')
    plt.show()


# %%
#OUTLIER REMOVAL
q1=df[nums].quantile(0.25)
q3=df[nums].quantile(0.75)
IQR=q3-q1
lower_fence=q1-1.5*IQR
upper=q3+1.5*IQR
print(q1)
print(q3)

# %%
outliers = (df[nums] < lower_fence) | (df[nums] > upper)
outliers

# %%
df_clean = df[~((df[nums] < lower_fence) | (df[nums] > upper)).any(axis=1)]

# %%
plt.figure(figsize=(10,10))
for i in nums:
    sns.boxplot(x=df_clean[i],color='brown')
    plt.show()


# %%
df_clean.isnull().sum()

# %%
df_clean.shape

# %%
dup=df_clean.duplicated()
df_clean[dup].shape[0]

# %%
sns.histplot(x=df_clean['price'],kde=True)

# %%
df_clean.columns

# %% [markdown]
# AFTER CLEANING DATASET AND OUTLIERS REMOVAL,DATA PREPROCESSING PHASE STARTs

# %%
df_clean.dtypes

# %%
df_clean['prefarea']

# %%
df['mainroad']

# %%
from sklearn.preprocessing import LabelEncoder,OrdinalEncoder,StandardScaler
le=LabelEncoder()
oe=OrdinalEncoder()
st=StandardScaler()
le

# %%
df_clean['prefarea']=le.fit_transform(df_clean['prefarea'])

# %%
df_clean['mainroad']=le.fit_transform(df_clean['mainroad'])
df_clean

# %%
df_clean['guestroom']=le.fit_transform(df_clean['guestroom'])
df_clean['basement']=le.fit_transform(df_clean['basement'])
df_clean['airconditioning']=le.fit_transform(df_clean['airconditioning'])
df_clean['hotwaterheating']=le.fit_transform(df_clean['hotwaterheating'])

# %%
df_clean['furnishingstatus']=oe.fit_transform(df_clean[['furnishingstatus']])

# %%
df_clean

# %%
from sklearn.model_selection import train_test_split

# %%
x=df_clean.iloc[:,1:]

# %%
x

# %%
y=df_clean.iloc[:,0]
y

# %%
X_train, X_test, y_train, y_test = train_test_split(
    x, y, test_size=0.20, random_state=42) 

# %% [markdown]
# TRAINING THE MODEL

# %%
from sklearn.compose import ColumnTransformer

# %%
preprocessor = ColumnTransformer(
    transformers=[
        ('area_scaler', StandardScaler(), ['area']) #STANDARDIZNG AREA ONLY
    ],
    remainder='passthrough'  # keeps other columns unchanged
)

# %%
from sklearn.linear_model import LinearRegression

# %%
linear=LinearRegression()
linear

# %%
from sklearn.pipeline import Pipeline

# %%
pp=Pipeline(steps=[
    ('prepare_data',preprocessor),
    ('model',linear)
])
pp

# %%
pp.fit(X_train,y_train)

# %%
predictions=pp.predict(X_test)

# %%
predictions

# %% [markdown]
# EVLUATING MODEL PERFORMANCE

# %%
from sklearn.metrics import mean_absolute_error,mean_squared_error,root_mean_squared_error
rooter=root_mean_squared_error(y_test,predictions)
mse=mean_squared_error(y_test,predictions)
mae=mean_absolute_error(y_test,predictions)

# %%
print(f"ROOT MEAN SQUARED ERROR IS {rooter}")
print(f"MEAN SQUARED ERROR IS {mse}")
print(f"MEAN ABS ERR IS {mae}")

# %%
df_clean.to_csv("Cleaned_Housing_Data.csv")

# %% [markdown]
# SAVING THE PIPLELINE MODEL

# %%
import joblib
mm=joblib.dump(pp,'linmodel.pkl')

# %%
joblib.load('linmodel.pkl')


