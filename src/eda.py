import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

def show_basic_info(df: pd.DataFrame):
    print("===== INFO =====")
    print(df.info())
    print("===== SHAPE =====")
    print(df.shape)
    print("===== MISSING VALUES =====")
    print(df.isnull().sum())

def plot_target_distribution(df: pd.DataFrame, target_col: str):
    sns.countplot(x=target_col, data=df)
    plt.title(f'{target_col} Distribution')
    plt.show()

def plot_numeric_distributions(df: pd.DataFrame):
    num_cols = df.select_dtypes(include=['int64', 'float64']).columns
    df[num_cols].hist(bins=20, figsize=(12, 8))
    plt.suptitle('Numerical Feature Distributions')
    plt.show()

def plot_categorical_vs_target(df: pd.DataFrame, target_col: str):
    cat_cols = df.select_dtypes(include=['object']).columns
    for col in cat_cols:
        plt.figure(figsize=(5, 3))
        sns.countplot(x=col, data=df, hue=target_col)
        plt.title(f'{col} vs {target_col}')
        plt.xticks(rotation=30)
        plt.tight_layout()
        plt.show()

def correlation_heatmap(df: pd.DataFrame):
    plt.figure(figsize=(10, 6))
    sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
    plt.title('Feature Correlations')
    plt.show()
