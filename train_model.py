"""
Run this script ONCE to train all models and save them.
Command: python train_model.py
"""

import pandas as pd
import numpy as np
from scipy import stats
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import joblib
import json
import os

# ── Load ──────────────────────────────────────────────────────────────────────
df = pd.read_csv('lung cancer dataset.csv')
print('Original shape:', df.shape)

# ── Clean ─────────────────────────────────────────────────────────────────────
df.replace('', np.nan, inplace=True)
df.replace(' ', np.nan, inplace=True)
df.drop(columns=['Patient Id', 'Result'], inplace=True, errors='ignore')

# ── Target: Level (Low=0, Medium=1, High=2) ───────────────────────────────────
target_col = 'Level'
level_map  = {'Low': 0, 'Medium': 1, 'High': 2}
df[target_col] = df[target_col].map(level_map)
df.dropna(subset=[target_col], inplace=True)
df[target_col] = df[target_col].astype(int)

# ── Encode categorical columns ────────────────────────────────────────────────
le = LabelEncoder()
for col in df.select_dtypes(include='object').columns:
    df[col] = le.fit_transform(df[col].astype(str))

df.fillna(df.median(), inplace=True)

# ── Features / target ─────────────────────────────────────────────────────────
X = df.drop(columns=[target_col])
y = df[target_col]

# ── SMOTE ─────────────────────────────────────────────────────────────────────
smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X, y)

# ── Outlier removal ───────────────────────────────────────────────────────────
df_res = pd.DataFrame(X_res, columns=X.columns)
df_res[target_col] = y_res.values
z = np.abs(stats.zscore(df_res.select_dtypes(include=np.number)))
df_clean = df_res[(z < 3).all(axis=1)].reset_index(drop=True)

# ── Drop highly correlated features ──────────────────────────────────────────
corr    = df_clean.corr()
upper   = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
to_drop = [c for c in upper.columns if any(upper[c].abs() > 0.95)]
df_clean.drop(columns=to_drop, inplace=True, errors='ignore')
print(f'Dropped correlated features: {to_drop}')

# ── Final features ────────────────────────────────────────────────────────────
X_final      = df_clean.drop(columns=[target_col])
y_final      = df_clean[target_col]
feature_names = X_final.columns.tolist()

# ── Scale ─────────────────────────────────────────────────────────────────────
scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X_final)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_final, test_size=0.2, random_state=42, stratify=y_final
)

# ── All models ────────────────────────────────────────────────────────────────
models = {
    'Random Forest':      RandomForestClassifier(n_estimators=100, random_state=42),
    'Logistic Regression':LogisticRegression(max_iter=1000, random_state=42),
    'AdaBoost':           AdaBoostClassifier(n_estimators=100, random_state=42),
    'KNN':                KNeighborsClassifier(n_neighbors=5),
    'Decision Tree':      DecisionTreeClassifier(random_state=42),
    'SVM':                SVC(kernel='rbf', probability=True, random_state=42),
    'Naive Bayes':        GaussianNB(),
    'Gradient Boosting':  GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, random_state=42),
    'XGBoost':            XGBClassifier(n_estimators=100, learning_rate=0.1,
                                        use_label_encoder=False, eval_metric='mlogloss', random_state=42),
}

# ── Train & save each model ───────────────────────────────────────────────────
os.makedirs('models', exist_ok=True)
accuracies = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    acc = model.score(X_test, y_test)
    accuracies[name] = round(acc, 4)
    filename = name.lower().replace(' ', '_') + '.pkl'
    joblib.dump(model, f'models/{filename}')
    print(f'{name:25s} accuracy: {acc:.4f}  → saved as models/{filename}')

# ── Save scaler & metadata ────────────────────────────────────────────────────
joblib.dump(scaler, 'models/scaler.pkl')

meta = {
    'feature_names': feature_names,
    'dropped_cols':  to_drop,
    'label_map':     {'0': 'Low', '1': 'Medium', '2': 'High'},
    'accuracies':    accuracies,
    'model_files': {
        name: name.lower().replace(' ', '_') + '.pkl'
        for name in models
    }
}
with open('model_meta.json', 'w') as f:
    json.dump(meta, f, indent=2)

print('\nAll models saved in models/ folder')
print('Best model:', max(accuracies, key=accuracies.get),
      f'({max(accuracies.values()):.4f})')
