import os
import random
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import torchvision.models as models

# 1. Sabit tohum (seed=42) ve cihaz ayarı
def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

seed_everything(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Kullanılan cihaz: {device}")

# 2. Veri ve dosya yollarını eşleştir
base_path = '/kaggle/input/datasets/ahmettalatycesoy/bau-capstone'
gt = pd.read_csv(f'{base_path}/MILK10k_Training_GroundTruth.csv')
meta = pd.read_csv(f'{base_path}/MILK10k_Training_Metadata.csv')

image_paths = {}
for root, dirs, files in os.walk(base_path):
    for f in files:
        if f.lower().endswith('.jpg'):
            image_paths[f.split('.')[0]] = os.path.join(root, f)

clin_df = meta[meta['image_type'] == 'clinical: close-up'][['lesion_id', 'isic_id']].rename(columns={'isic_id': 'clin_id'})
derm_df = meta[meta['image_type'] == 'dermoscopic'][['lesion_id', 'isic_id']].rename(columns={'isic_id': 'derm_id'})

meta_unique = meta.drop_duplicates(subset=['lesion_id'])[['lesion_id', 'age_approx', 'sex', 'skin_tone_class', 'site']]
df = gt.merge(meta_unique, on='lesion_id').merge(clin_df, on='lesion_id').merge(derm_df, on='lesion_id')

df['clin_path'] = df['clin_id'].map(image_paths)
df['derm_path'] = df['derm_id'].map(image_paths)
df = df.dropna(subset=['clin_path', 'derm_path']).reset_index(drop=True)

classes = ['AKIEC', 'BCC', 'BEN_OTH', 'BKL', 'DF', 'INF', 'MAL_OTH', 'MEL', 'NV', 'SCCKA', 'VASC']
df['target'] = np.argmax(df[classes].values, axis=1)

# 3. Metadata ön işleme ve ortak seed=42 ayrımı
meta_feat = df[['age_approx', 'sex', 'skin_tone_class', 'site']].copy()
meta_feat['age_approx'] = meta_feat['age_approx'].fillna(meta_feat['age_approx'].median())
meta_feat['skin_tone_class'] = meta_feat['skin_tone_class'].fillna(-1)
meta_feat['sex'] = meta_feat['sex'].fillna('unknown')
meta_feat['site'] = meta_feat['site'].fillna('unknown')
meta_feat = pd.get_dummies(meta_feat, columns=['sex', 'site'], drop_first=True).astype(np.float32)

train_idx, val_idx = train_test_split(np.arange(len(df)), test_size=0.2, random_state=42, stratify=df['target'])

scaler = StandardScaler()
X_meta_train = scaler.fit_transform(meta_feat.iloc[train_idx])
X_meta_val = scaler.transform(meta_feat.iloc[val_idx])

# 4. Doğrulama Dataset ve DataLoader
class MILKFusionDataset(Dataset):
    def __init__(self, clin_paths, derm_paths, meta_arr, targets, transform=None):
        self.clin_paths = clin_paths
        self.derm_paths = derm_paths
        self.meta = torch.tensor(meta_arr, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.long)
        self.transform = transform

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        c_img = Image.open(self.clin_paths[idx]).convert('RGB').resize((224, 224))
        d_img = Image.open(self.derm_paths[idx]).convert('RGB').resize((224, 224))
        if self.transform:
            c_img = self.transform(c_img)
            d_img = self.transform(d_img)
        return c_img, d_img, self.meta[idx], self.targets[idx]

val_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

val_ds = MILKFusionDataset(
    df.iloc[val_idx]['clin_path'].values,
    df.iloc[val_idx]['derm_path'].values,
    X_meta_val,
    df.iloc[val_idx]['target'].values,
    val_transform
)
val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)

# 5. Multi-Modal Füzyon Mimarisi ve Kayıtlı Ağırlıkların Yüklenmesi
class MultiModalFusionNet(nn.Module):
    def __init__(self, meta_dim, num_classes=11):
        super().__init__()
        self.clin_backbone = models.efficientnet_b0(weights=None)
        self.clin_backbone.classifier = nn.Identity()

        self.derm_backbone = models.efficientnet_b0(weights=None)
        self.derm_backbone.classifier = nn.Identity()

        self.meta_net = nn.Sequential(
            nn.Linear(meta_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        self.classifier = nn.Sequential(
            nn.Linear(1280 + 1280 + 64, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, num_classes)
        )

    def forward(self, clin, derm, meta):
        f_clin = self.clin_backbone(clin)
        f_derm = self.derm_backbone(derm)
        f_meta = self.meta_net(meta)
        combined = torch.cat([f_clin, f_derm, f_meta], dim=1)
        return self.classifier(combined)

model = MultiModalFusionNet(meta_dim=X_meta_val.shape[1], num_classes=11).to(device)
model.load_state_dict(torch.load('best_fusion_model.pth', map_location=device))
model.eval()

# 6. Doğrulama Seti Tahminleri
all_preds, all_targets = [], []
with torch.no_grad():
    for clin, derm, meta_b, y_b in val_loader:
        clin, derm, meta_b = clin.to(device), derm.to(device), meta_b.to(device)
        out = model(clin, derm, meta_b)
        preds = torch.argmax(out, dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_targets.extend(y_b.numpy())

all_preds = np.array(all_preds)
all_targets = np.array(all_targets)
val_tones = df.iloc[val_idx]['skin_tone_class'].fillna(-1).astype(int).values

# 7. Ten Rengi (Skin Tone Class 0-5) Bazında Adalet / Performans Analizi
print("\n=== TEN RENGİ (SKIN TONE CLASS 0-5) PERFORMANS ANALİZİ ===\n")
print(f"{'Skin Tone':<14} | {'Örnek (N)':<10} | {'Accuracy':<10} | {'Macro F1':<10}")
print("-" * 52)

results = []
for tone in range(6):
    mask = (val_tones == tone)
    n_samples = int(mask.sum())
    if n_samples > 0:
        acc = accuracy_score(all_targets[mask], all_preds[mask])
        mf1 = f1_score(all_targets[mask], all_preds[mask], average='macro', zero_division=0)
        print(f"Tone {tone:<9} | {n_samples:<10} | {acc:<10.4f} | {mf1:<10.4f}")
        results.append({'skin_tone_class': f'Tone {tone}', 'count': n_samples, 'accuracy': round(acc, 4), 'macro_f1': round(mf1, 4)})
    else:
        print(f"Tone {tone:<9} | {0:<10} | {'N/A':<10} | {'N/A':<10}")

missing_mask = (val_tones == -1)
if missing_mask.sum() > 0:
    n_miss = int(missing_mask.sum())
    acc_miss = accuracy_score(all_targets[missing_mask], all_preds[missing_mask])
    mf1_miss = f1_score(all_targets[missing_mask], all_preds[missing_mask], average='macro', zero_division=0)
    print(f"{'Bilinmeyen':<14} | {n_miss:<10} | {acc_miss:<10.4f} | {mf1_miss:<10.4f}")

print("-" * 52)
overall_acc = accuracy_score(all_targets, all_preds)
overall_f1 = f1_score(all_targets, all_preds, average='macro', zero_division=0)
print(f"{'GENEL TOPLAM':<14} | {len(all_targets):<10} | {overall_acc:<10.4f} | {overall_f1:<10.4f}")
