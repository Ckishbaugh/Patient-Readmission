import pandas as pd

df = pd.read_csv("data/processed/diabetic_processed.csv")
print(df.shape)

print(df.dtypes.value_counts())
print(df.select_dtypes(include='object').columns.tolist())

df_cleaned = df.drop(columns=['encounter_id', 'patient_nbr', 'diag_1', 'diag_2', 'diag_3', 'examide', 'citoglipton'])
print(df_cleaned.shape)

# diag_1, diag_2, diag_3 dropped due to high cardinality
# hundreds of unique ICD codes would require domain-specific grouping

print(df_cleaned.nunique().sort_values()) 

print(df_cleaned['age'].value_counts())

df_cleaned = df_cleaned[df_cleaned['gender'] != 'Unknown/Invalid']

age_map = {
    '[0-10)': 5,
    '[10-20)': 15,
    '[20-30)': 25,
    '[30-40)': 35,
    '[40-50)': 45,
    '[50-60)': 55,
    '[60-70)': 65,
    '[70-80)': 75,
    '[80-90)': 85,
    '[90-100)': 95
}
df_cleaned['age'] = df_cleaned['age'].map(age_map) 

# The 'age' column is now numeric, which is more suitable for modeling. The age groups have been replaced with their corresponding midpoint values to retain the ordinal nature of the data while making it easier for algorithms to process.

print(df_cleaned['age'].value_counts())

print(df_cleaned['gender'].value_counts())
print(df_cleaned['age'].unique())
print(df_cleaned.shape)

print(df_cleaned.select_dtypes(include='object').columns.tolist())

df_cleaned = pd.get_dummies(df_cleaned, 
                             columns=['race', 'gender', 'medical_specialty', 
                                      'metformin', 'repaglinide', 'nateglinide',
                                      'chlorpropamide', 'glimepiride', 'acetohexamide',
                                      'glipizide', 'glyburide', 'tolbutamide',
                                      'pioglitazone', 'rosiglitazone', 'acarbose',
                                      'miglitol', 'troglitazone', 'tolazamide',
                                      'insulin', 'glyburide-metformin', 'glipizide-metformin',
                                      'glimepiride-pioglitazone', 'metformin-rosiglitazone',
                                      'metformin-pioglitazone', 'change', 'diabetesMed'],
                             drop_first=True)

print(df_cleaned.shape)
print(df_cleaned.dtypes.value_counts())

df_cleaned = df_cleaned.astype({col: int for col in df_cleaned.select_dtypes(include='bool').columns}) # Convert boolean columns to integers (0 and 1) for better compatibility with machine learning algorithms.
print(df_cleaned.dtypes.value_counts()) 

print(df_cleaned.shape)
print(df_cleaned.isnull().sum().sum())
print(df_cleaned['readmitted'].value_counts())

df_cleaned.to_csv(r'data/features/diabetic_features.csv', index=False)

## Run in terminal: 
# python src/feature_store.py --csv data/diabetic_features.csv 
# python src/train.py 
# mlflow ui

