import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import resample
from sklearn.metrics import classification_report, accuracy_score
from xgboost import XGBClassifier
from matplotlib import pyplot as plt

# Load and clean dataset
df = pd.read_csv('cdc_covid_data.csv')
df = df[df['hosp_yn'].isin(['Yes', 'No'])]
df['hosp_yn'] = df['hosp_yn'].map({'Yes': 1, 'No': 0})

# Drop rows with missing/unknown key features
df = df[
    df['sex'].notna() &
    df['age_group'].notna() &
    df['race_ethnicity_combined'].notna() &
    df['medcond_yn'].isin(['Yes', 'No'])
]

# Undersample majority class (0 = No)
df_majority = df[df['hosp_yn'] == 0]
df_minority = df[df['hosp_yn'] == 1]
df_majority_downsampled = resample(
    df_majority,
    replace=False,
    n_samples=len(df_minority),
    random_state=42
)
df_balanced = pd.concat([df_majority_downsampled, df_minority])
df_balanced = df_balanced.sample(frac=1, random_state=42)

# Prepare feature set and target
feature_cols = ['sex', 'age_group', 'race_ethnicity_combined', 'medcond_yn']
X = df_balanced[feature_cols].copy()
y = df_balanced['hosp_yn']

# Encode categorical features with LabelEncoder
encoders = {}
for col in feature_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    encoders[col] = le

# Save encoders
joblib.dump(encoders, 'label_encoders.pkl')
print("🧠 Label encoders saved as label_encoders.pkl")

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Define XGBoost model
xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss')

# Define parameter grid
param_grid = {
    'n_estimators': [100, 150],
    'max_depth': [3, 5],
    'learning_rate': [0.01, 0.1],
    'subsample': [0.8, 1],
    'colsample_bytree': [0.8, 1]
}

# Set up GridSearchCV
grid = GridSearchCV(
    estimator=xgb,
    param_grid=param_grid,
    scoring='f1',
    cv=3,
    verbose=1,
    n_jobs=-1
)

# Train and tune
grid.fit(X_train, y_train)

import seaborn as sns
import numpy as np

# Best model and results
print("✅ Best Parameters:", grid.best_params_)
print("🔍 Best F1 Score (CV):", grid.best_score_)

# Evaluate on test set
best_model = grid.best_estimator_
y_pred = best_model.predict(X_test)

print("\n📊 Classification Report on Test Set:")
report = classification_report(y_test, y_pred, target_names=["No Hospital", "Hospital"])
print(report)

# Save classification report
with open("xgb_tuned_classification_report.txt", "w") as f:
    f.write(report)

# ✅ Final accuracy
acc = accuracy_score(y_test, y_pred)
print(f"✅ Final Accuracy: {acc:.4f}")

# Save model
joblib.dump(best_model, 'best_xgb_model.pkl')
print("📦 Model saved as best_xgb_model.pkl")

# === Optional: Visualization of hyperparameter tuning ===
# Create a DataFrame from grid results
results_df = pd.DataFrame(grid.cv_results_)

# Pivot for heatmap (e.g., max_depth vs learning_rate)
heatmap_data = results_df.pivot_table(
    values='mean_test_score',
    index='param_max_depth',
    columns='param_learning_rate'
)

plt.figure(figsize=(6, 4))
sns.heatmap(heatmap_data, annot=True, fmt=".3f", cmap='YlGnBu')
plt.title("Grid Search F1 Score (CV)\nmax_depth vs learning_rate")
plt.xlabel("Learning Rate")
plt.ylabel("Max Depth")
plt.tight_layout()
plt.savefig("xgb_gridsearch_heatmap.png")
plt.show()
