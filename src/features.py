import pandas as pd




def basic_feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
"""Create a few domain-specific features commonly useful for loan datasets."""
df = df.copy()

if 'ApplicantIncome' in df.columns and 'CoapplicantIncome' in df.columns:
df['TotalIncome'] = df['ApplicantIncome'] + df['CoapplicantIncome']

if 'LoanAmount' in df.columns and 'Loan_Amount_Term' in df.columns:
df['LoanAmountTermRatio'] = df['LoanAmount'] / (df['Loan_Amount_Term'] + 1)
return df