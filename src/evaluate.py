from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix




def evaluate_model(model, X_test, y_test):
y_pred = model.predict(X_test)
y_proba = None
try:
y_proba = model.predict_proba(X_test)[:,1]
except Exception:
pass


results = {
'accuracy': accuracy_score(y_test, y_pred),
'confusion_matrix': confusion_matrix(y_test, y_pred)
}
if y_proba is not None:
results['roc_auc'] = roc_auc_score(y_test, y_proba)
return results