import os
import random
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, classification_report, confusion_matrix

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

# 3. Metadata ön işleme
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

# 4. RAM'i doldurmadan anlık okuma yapan Dataset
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

train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

train_ds = MILKFusionDataset(
    df.iloc[train_idx]['clin_path'].values,
    df.iloc[train_idx]['derm_path'].values,
    X_meta_train,
    df.iloc[train_idx]['target'].values,
    train_transform
)
val_ds = MILKFusionDataset(
    df.iloc[val_idx]['clin_path'].values,
    df.iloc[val_idx]['derm_path'].values,
    X_meta_val,
    df.iloc[val_idx]['target'].values,
    val_transform
)

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0)
val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)

# 5. Multi-Modal Füzyon Mimarisi (2x EfficientNet-B0 + Metadata MLP)
class MultiModalFusionNet(nn.Module):
    def __init__(self, meta_dim, num_classes=11):
        super().__init__()
        self.clin_backbone = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        self.clin_backbone.classifier = nn.Identity()

        self.derm_backbone = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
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

model = MultiModalFusionNet(meta_dim=X_meta_train.shape[1], num_classes=11).to(device)

# Sınıf dengesizliği için ters karekök ağırlıklı kayıp fonksiyonu
class_counts = np.bincount(df.iloc[train_idx]['target'].values)
class_weights = 1.0 / np.sqrt(class_counts)
class_weights = class_weights / class_weights.sum() * 11
criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32).to(device))

optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)
scaler_amp = torch.amp.GradScaler('cuda')

# 6. Eğitim ve Doğrulama Döngüsü (10 Epoch)
best_f1 = 0.0
print("\nEğitim başlıyor (10 Epoch)...\n")

for epoch in range(1, 11):
    model.train()
    train_loss = 0.0
    for clin, derm, meta_b, y_b in train_loader:
        clin, derm, meta_b, y_b = clin.to(device), derm.to(device), meta_b.to(device), y_b.to(device)
        optimizer.zero_grad()
        with torch.amp.autocast('cuda'):
            out = model(clin, derm, meta_b)
            loss = criterion(out, y_b)
        scaler_amp.scale(loss).backward()
        scaler_amp.step(optimizer)
        scaler_amp.update()
        train_loss += loss.item() * y_b.size(0)
    scheduler.step()

    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for clin, derm, meta_b, y_b in val_loader:
            clin, derm, meta_b = clin.to(device), derm.to(device), meta_b.to(device)
            with torch.amp.autocast('cuda'):
                out = model(clin, derm, meta_b)
            preds = torch.argmax(out, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(y_b.numpy())

    val_f1 = f1_score(all_targets, all_preds, average='macro')
    status = ""
    if val_f1 > best_f1:
        best_f1 = val_f1
        torch.save(model.state_dict(), 'best_fusion_model.pth')
        status = " --> [YENİ EN İYİ MODEL KAYDEDİLDİ]"
    print(f"Epoch {epoch:02d}/10 | Train Loss: {train_loss/len(train_ds):.4f} | Val Macro F1: {val_f1:.4f}{status}")

print(f"\nEğitim Tamamlandı! En Yüksek Validation Macro F1: {best_f1:.4f}\n")

# 7. Sınıf Bazlı Rapor ve Confusion Matrix
model.load_state_dict(torch.load('best_fusion_model.pth'))
model.eval()

all_preds, all_targets = [], []
with torch.no_grad():
    for clin, derm, meta_b, y_b in val_loader:
        clin, derm, meta_b = clin.to(device), derm.to(device), meta_b.to(device)
        with torch.amp.autocast('cuda'):
            out = model(clin, derm, meta_b)
        preds = torch.argmax(out, dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_targets.extend(y_b.numpy())

print("=== EN İYİ FÜZYON MODELİ SINIF BAZLI RAPOR ===\n")
print(classification_report(all_targets, all_preds, target_names=classes, zero_division=0))

cm = confusion_matrix(all_targets, all_preds)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
plt.title(f'Multi-Modal Füzyon Modeli - Confusion Matrix (Macro F1: {best_f1:.4f})')
plt.xlabel('Tahmin Edilen Sınıf')
plt.ylabel('Gerçek Sınıf')
plt.tight_layout()
plt.savefig('fusion_confusion_matrix.png', dpi=300)
