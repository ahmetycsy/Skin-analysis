import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score, classification_report

# 1. Veri setlerini yükle
base_path = '/kaggle/input/datasets/ahmettalatycesoy/bau-capstone'
gt = pd.read_csv(f'{base_path}/MILK10k_Training_GroundTruth.csv')
meta = pd.read_csv(f'{base_path}/MILK10k_Training_Metadata.csv')

# 2. Her lezyon için tek satır metadata al ve etiketlerle birleştir
meta_unique = meta.drop_duplicates(subset=['lesion_id'])
df = pd.merge(gt, meta_unique, on='lesion_id')

classes = ['AKIEC', 'BCC', 'BEN_OTH', 'BKL', 'DF', 'INF', 'MAL_OTH', 'MEL', 'NV', 'SCCKA', 'VASC']
df['target'] = np.argmax(df[classes].values, axis=1)

# 3. Metadata özelliklerini hazırla
features = ['age_approx', 'sex', 'skin_tone_class', 'site']
X = df[features].copy()
X['age_approx'] = X['age_approx'].fillna(X['age_approx'].median())
X['skin_tone_class'] = X['skin_tone_class'].fillna(-1)
X['sex'] = X['sex'].fillna('unknown')
X['site'] = X['site'].fillna('unknown')

X = pd.get_dummies(X, columns=['sex', 'site'], drop_first=True).astype(np.float32)
y = df['target'].values

# 4. Sabit seed=42 ile eğitim/doğrulama ayrımı (80/20)
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. Model 1: Random Forest Baseline
rf_clf = RandomForestClassifier(
    n_estimators=200, class_weight='balanced', random_state=42, n_jobs=-1
)
rf_clf.fit(X_train, y_train)
rf_preds = rf_clf.predict(X_val)

print("=== 1. METADATA-ONLY RANDOM FOREST SONUCU ===")
print(f"Accuracy: {accuracy_score(y_val, rf_preds):.4f} | Macro F1: {f1_score(y_val, rf_preds, average='macro'):.4f}\n")
print(classification_report(y_val, rf_preds, target_names=classes, zero_division=0))

# 6. Model 2: StandardScaler + Logistic Regression Baseline
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

lr_clf = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
lr_clf.fit(X_train_scaled, y_train)
lr_preds = lr_clf.predict(X_val_scaled)

print("\n=== 2. METADATA-ONLY LOGISTIC REGRESSION SONUCU ===")
print(f"Accuracy: {accuracy_score(y_val, lr_preds):.4f} | Macro F1: {f1_score(y_val, lr_preds, average='macro'):.4f}\n")
print(classification_report(y_val, lr_preds, target_names=classes, zero_division=0))
