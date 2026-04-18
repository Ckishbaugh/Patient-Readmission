import pandas as pd
import numpy as np


df = pd.read_csv("data/raw/diabetic_data.csv")

print(df.shape)
print(df.head())
print(df['readmitted'].value_counts().to_string())


df['readmitted'] = df['readmitted'].map({'NO': 0, '>30': 0, '<30': 1}) # Converting values to binary: 0 for not readmitted or >30 readmission, 1 for readmitted within 30 days
df.replace('?', np.nan, inplace=True) 
print(df['readmitted'].value_counts().to_string())

df.to_csv(r'data/processed/diabetic_processed.csv', index=False)

print(df.isnull().sum()[df.isnull().sum() > 0]) # Check for missing values in the dataset
print((df == '?').sum()[( df == '?').sum() > 0]) # Check for '?' values in the dataset -- hidding missing values

df_cleaned = df.drop(columns=['weight', 'max_glu_serum', 'A1Cresult', 'payer_code'])
df_cleaned['medical_specialty'].fillna('Unknown', inplace=True)
df_cleaned['race'].fillna(df_cleaned['race'].mode()[0], inplace=True)
df_cleaned.dropna(subset=['diag_1', 'diag_2', 'diag_3'], inplace=True)
print(df_cleaned.isnull().sum().sum())
print((df_cleaned == '?').sum().sum())

print(df_cleaned.isnull().sum()[df_cleaned.isnull().sum() > 0])
print(df_cleaned.shape)
print(df_cleaned.isnull().sum().sum())
print((df_cleaned == '?').sum().sum())

df_cleaned.to_csv(r'data/processed/diabetic_processed.csv', index=False)