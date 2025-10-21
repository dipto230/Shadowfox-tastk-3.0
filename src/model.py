import argparse
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
from pathlib import Path

from src.utils import load_raw, basic_feature_engineering, build_preprocessing_pipeline

MODELS_DIR = Path("models")

def train_save_model(raw_path=None):
    if raw_path is None:
        raise ValueError("Please provide a CSV file path using --data")

    df = load_raw(raw_path)
    df = basic_feature_engineering(df)

    target_col = 'Loan_Status' if 'Loan_Status' in df.columns else 'Target'

    X = df.drop(columns=[target_col])
    y = df[target_col].map({'Y': 1, 'N': 0}) if df[target_col].dtype == object else df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    numeric_features = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_features = X_train.select_dtypes(include=['object', 'category', 'bool']).columns.tolist()

    preprocessor = build_preprocessing_pipeline(numeric_features, categorical_features)

    from sklearn.pipeline import Pipeline
    clf = Pipeline([
        ('preprocessor', preprocessor),
        ('rf', RandomForestClassifier(random_state=42))
    ])

    param_grid = {
        'rf__n_estimators': [100, 200],
        'rf__max_depth': [None, 8, 16]
    }

    search = GridSearchCV(clf, param_grid, cv=3, n_jobs=-1, scoring='accuracy')
    search.fit(X_train, y_train)

    best = search.best_estimator_
    preds = best.predict(X_test)

    print('Best params:', search.best_params_)
    print('Test accuracy:', accuracy_score(y_test, preds))
    print(classification_report(y_test, preds))

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / 'loan_rf_pipeline.joblib'
    joblib.dump(best, model_path)
    print('Saved model to', model_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--data', help='path to csv file', default=None)
    args = parser.parse_args()

    if args.train:
        train_save_model(args.data)
