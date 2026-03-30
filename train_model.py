import pandas as pd
import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, roc_auc_score

# Load data
df = pd.read_csv("factory_sensor_data.csv")
print("Dataset shape:", df.shape)
print("Failure distribution:\n", df['Failure'].value_counts())

# Features
FEATURE_COLS = [
    "Temperature_C", "Vibration_mms", "Pressure_bar",
    "RPM", "Current_A", "Oil_Level_pct", "Runtime_Hours", "Health_Score"
]
TARGET = "Failure"

# Encode machine type
le = LabelEncoder()
df['Machine_Type_enc'] = le.fit_transform(df['Machine_Type'])
FEATURE_COLS.append('Machine_Type_enc')

X = df[FEATURE_COLS]
y = df[TARGET]

# Train / Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train Random Forest
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_leaf=5,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]
print("\n📊 Model Performance:")
print(classification_report(y_test, y_pred))
print("AUC-ROC Score:", round(roc_auc_score(y_test, y_prob), 4))

# Feature Importance
importances = pd.DataFrame({
    'Feature': FEATURE_COLS,
    'Importance': model.feature_importances_
}).sort_values('Importance', ascending=False)
print("\n🔍 Feature Importances:")
print(importances.to_string(index=False))

# Save model
model_data = {
    'model': model,
    'features': FEATURE_COLS,
    'label_encoder': le,
    'machine_types': list(le.classes_),
    'accuracy': round(model.score(X_test, y_test) * 100, 1)
}
with open('rf_model.pkl', 'wb') as f:
    pickle.dump(model_data, f)

print("\n✅ Model saved to rf_model.pkl")