import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler




class RareLabelEncoder(BaseEstimator, TransformerMixin):
"""Group rare categories into 'Other'"""
def __init__(self, tol=0.01, variables=None):
self.tol = tol
self.variables = variables


def fit(self, X, y=None):
X = X.copy()
self.frequent_labels_ = {}
for var in self.variables:
t = X[var].value_counts(normalize=True)
self.frequent_labels_[var] = list(t[t >= self.tol].index)
return self


def transform(self, X):
X = X.copy()
for var in self.variables:
X[var] = np.where(X[var].isin(self.frequent_labels_[var]), X[var], 'Other')
return X




def build_preprocessing_pipeline(numeric_features, categorical_features):
numeric_pipeline = Pipeline([
("imputer", SimpleImputer(strategy="median")),
("scaler", StandardScaler())
])


categorical_pipeline = Pipeline([
("imputer", SimpleImputer(strategy="most_frequent")),
("rare", RareLabelEncoder(tol=0.02, variables=categorical_features)),
("ohe", OneHotEncoder(handle_unknown="ignore", sparse=False))
])


from sklearn.compose import ColumnTransformer


preprocessor = ColumnTransformer([
("num", numeric_pipeline, numeric_features),
("cat", categorical_pipeline, categorical_features)
])


return preprocessor