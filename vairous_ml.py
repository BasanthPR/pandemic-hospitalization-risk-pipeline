import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
    roc_curve
)
from sklearn.utils import resample
from xgboost import XGBClassifier, plot_importance
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Load raw dataset
df = pd.read_csv('cdc_covid_data.csv')
df = df[df['hosp_yn'].isin(['Yes', 'No'])]
df['hosp_yn'] = df['hosp_yn'].map({'Yes': 1, 'No': 0})

df = df[
    df['sex'].notna() &
    df['age_group'].notna() &
    df['race_ethnicity_combined'].notna() &
    df['medcond_yn'].isin(['Yes', 'No'])
]

# Balance classes
df_majority = df[df['hosp_yn'] == 0]
df_minority = df[df['hosp_yn'] == 1]
df_majority_downsampled = resample(df_majority, replace=False, n_samples=len(df_minority), random_state=42)
df_balanced = pd.concat([df_majority_downsampled, df_minority]).sample(frac=1, random_state=42)

X = df_balanced.drop(columns=['hosp_yn', 'cdc_case_earliest_dt', 'current_status', 'icu_yn', 'death_yn'])
y = df_balanced['hosp_yn']
X = pd.get_dummies(X, dummy_na=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- Model Training ---
models = {
    'Logistic Regression': LogisticRegression(max_iter=200),
    'Random Forest': RandomForestClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss')
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    results[name] = {'model': model, 'accuracy': acc, 'preds': preds}
    print(f"{name} Accuracy: {acc:.4f}")

xgb_model = results['XGBoost']['model']
xgb_preds = results['XGBoost']['preds']
logreg_model = results['Logistic Regression']['model']
logreg_preds = results['Logistic Regression']['preds']
rf_model = results['Random Forest']['model']
rf_preds = results['Random Forest']['preds']
joblib.dump(xgb_model, 'model.pkl')
print("✅ XGBoost model saved as model.pkl")

# === Visualization ===

# 1. Accuracy Comparison
plt.figure(figsize=(6,4))
sns.barplot(x=list(results.keys()), y=[r['accuracy'] for r in results.values()], palette="viridis")
plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy")
plt.ylim(0, 1)
plt.savefig("model_accuracy_comparison.png")
plt.show()

# 2. Confusion Matrix
plt.figure(figsize=(12,4))
for i, (name, r) in enumerate(results.items()):
    cm = confusion_matrix(y_test, r['preds'])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0, 1])
    plt.subplot(1, 3, i+1)
    disp.plot(cmap='Blues', ax=plt.gca(), colorbar=False)
    plt.title(f"{name} Confusion Matrix")
    plt.tight_layout()
    plt.savefig(f"{name.lower().replace(' ', '_')}_confusion_matrix.png")
    plt.show()

# 3. ROC Curve
plt.figure(figsize=(8,6))
for name, r in results.items():
    if name == 'Logistic Regression':
        probs = logreg_model.predict_proba(X_test)[:, 1]
    elif name == 'Random Forest':
        probs = rf_model.predict_proba(X_test)[:, 1]
    else:
        probs = xgb_model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, probs)
    auc = roc_auc_score(y_test, probs)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.2f})")
    plt.title(f"{name} ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.savefig(f"{name.lower().replace(' ', '_')}_roc_curve.png")
    plt.show()

# 4. Classification Report
for name, r in results.items():
    print(f"--- {name} Classification Report ---")
    print(classification_report(y_test, r['preds']))
    print("\n")
    with open(f"{name.lower().replace(' ', '_')}_classification_report.txt", "w") as f:
        f.write(classification_report(y_test, r['preds']))
    print(f"✅ {name} classification report saved as {name.lower().replace(' ', '_')}_classification_report.txt")

# 5. Feature Importance for all models
for name, r in results.items():
    model = r['model']
    if name == 'Logistic Regression':
        importance = pd.Series(model.coef_[0], index=X.columns).sort_values(ascending=False)
    elif name == 'Random Forest':
        importance = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
    else:
        importance = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
    
    plt.figure(figsize=(10,6))
    sns.barplot(x=importance.values[:10], y=importance.index[:10], palette="viridis")
    plt.title(f"{name} Top 10 Feature Importances")
    plt.xlabel("Importance Score")
    plt.ylabel("Feature")
    plt.savefig(f"{name.lower().replace(' ', '_')}_feature_importance.png")
    plt.show()