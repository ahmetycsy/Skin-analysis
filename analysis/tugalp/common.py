"""Tuğalp'in analiz scriptleri için ortak yardımcılar.

Sitedeki uygulamayla birebir aynı hesap yapılır:
  * görüntü ön işleme ve model yükleme: gradcam.preprocess / gradcam.load_image_model (değiştirilmeden kullanılır)
  * topluluk (ensemble) ortalaması ve sıcaklık ölçekleme: predictor.RealPredictor ile aynı formül
  * yönlendirme (öncelikli / değerlendirme / iyi huylu görünüm): app.assess ile aynı kural; eşikler predictor.py'den okunur,
    böylece predictor.py'de bir eşik değişirse bu scriptler de otomatik olarak yeni kuralı kullanır.

Lezyon bazlı veri ve model ağırlıkları repoda yoktur (.gitignore). Varsayılan yollar Ahmet'in scriptleriyle aynı:
  modeller      : <repo>/models/  (model_config.json + .pt; Hugging Face'teki gizli repo ya da Kaggle çıktısı)
  PAD sonuçları : ~/Downloads/sonuclar/pad/  (Kaggle'daki pad_clin_train notebook'unun pad_clin_sonuclar.zip çıktısı)
  doğrulama     : ~/Downloads/sonuclar/val_ensemble_predictions.csv  (analysis/val_predictions.py çıktısı)
  MILK10k OOF   : ~/Downloads/sonuclar/cv_ozet/oof/<run>/val_probs_<run>.npy ve val_ids_<run>.csv
                  (analysis/tugalp/cv/cv_summary.py çıktısı: kaggle/milk10k_train_cv.ipynb ile 5 katın out-of-fold tahminleri)
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

from predictor import (CLASSES, GROUPS, MALIGN, PREMALIGN, MEL_SAFETY, PRIORITY_RULE, PRIORITY_TYPE_T,  # noqa: E402
                       PRIORITY_TYPES, REFER_MALIGN_OR_PRE, REFER_URGENT_MALIGN, UNCERTAIN_GAP, UNCERTAIN_TOP)

BORDER_MARGIN = 0.05  # app.py'deki BORDER_MARGIN ile aynı (sınırda uyarısı)

SONUC = os.path.expanduser("~/Downloads/sonuclar")
DEFAULT_MODEL_DIR = os.path.join(ROOT, "models")
DEFAULT_PAD_DIR = os.path.join(SONUC, "pad")
DEFAULT_VAL = os.path.join(SONUC, "val_ensemble_predictions.csv")
DEFAULT_OOF = os.path.join(SONUC, "cv_ozet", "oof")
RESULTS = os.path.join(HERE, "tablolar")

K = len(CLASSES)
IDX = {c: i for i, c in enumerate(CLASSES)}
MAL = np.array([GROUPS[c] == MALIGN for c in CLASSES])
PRE = np.array([GROUPS[c] == PREMALIGN for c in CLASSES])
FAST = np.isin(CLASSES, PRIORITY_TYPES)
LEVELS = ["iyi huylu görünüm", "değerlendirme", "öncelikli"]


# ----------------------------------------------------------------------------- model ve olasılıklar
class Ensemble:
    """Bir moddaki (hekim / hasta) modelleri yükler; ham ensemble olasılığı ve kalibre olasılık verir."""

    def __init__(self, model_dir: str, mode: str = "hasta", image_type: str = "clin", threads: int = 2):
        import torch
        from gradcam import load_image_model
        torch.set_num_threads(threads)
        self.cfg = json.load(open(os.path.join(model_dir, "model_config.json")))
        self.mode, self.image_type = mode, image_type
        self.runs = self.cfg["modes"][mode]["members"][image_type]
        self.T = float(self.cfg["modes"][mode]["temperature"])
        self.nets = {r: load_image_model(os.path.join(model_dir, self.cfg["models"][r]["file"]),
                                         self.cfg["models"][r]["timm_name"], K) for r in self.runs}

    def raw(self, imgs) -> np.ndarray:
        """PIL görüntü listesi -> (n, 11) ham ortalama (yatay çevirme ortalaması dahil, kalibrasyondan önce)."""
        import torch
        from gradcam import preprocess
        out = []
        for r in self.runs:
            m = self.cfg["models"][r]
            x = torch.cat([preprocess(im, m["img_size"], m["mean"], m["std"])[0] for im in imgs])
            with torch.no_grad():
                p = (self.nets[r](x).softmax(1) + self.nets[r](torch.flip(x, dims=[3])).softmax(1)) / 2
            out.append(p.numpy().astype(np.float64))
        return np.mean(out, 0)


def calibrate(p: np.ndarray, T: float) -> np.ndarray:
    """Sıcaklık ölçekleme: p_k^(1/T) / sum_j p_j^(1/T)."""
    z = np.log(p + 1e-9) / T
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def temperature(model_dir: str, mode: str) -> float:
    return float(json.load(open(os.path.join(model_dir, "model_config.json")))["modes"][mode]["temperature"])


# ----------------------------------------------------------------------------- yönlendirme (app.assess ile aynı)
def triage(P: np.ndarray, mode: str = "hekim", rule: str | None = None, U: float | None = None,
           R: float | None = None, fast_t: float | None = None, mel: float | None = "default",
           use_uncertain: bool = True, exclude_maloth_alone: bool = False):
    """Kalibre olasılıklar (n, 11) -> (seviye, sınırda) dizileri. Seviye: 0 iyi huylu görünüm, 1 değerlendirme, 2 öncelikli.

    Varsayılanlar predictor.py'deki güncel eşiklerdir; analiz için tek tek değiştirilebilir.
    rule: "type" (MEL + SCCKA + MAL_OTH >= fast_t ve sevk ediliyorsa öncelikli) ya da "total" (kötü huylu toplamı >= U).
    mel: melanom güvenlik eşiği; None verilirse kural kapalıdır.
    exclude_maloth_alone: denenip benimsenmeyen kural; MAL_OTH olasılığı hiçbir toplama katılmaz.
    """
    P = np.atleast_2d(P)
    rule = rule or PRIORITY_RULE
    U = REFER_URGENT_MALIGN if U is None else U
    R = REFER_MALIGN_OR_PRE if R is None else R
    fast_t = PRIORITY_TYPE_T if fast_t is None else fast_t
    mel = MEL_SAFETY[mode] if mel == "default" else mel
    mal_mask, fast_mask = MAL.copy(), FAST.copy()
    if exclude_maloth_alone:
        mal_mask[IDX["MAL_OTH"]] = False
        fast_mask[IDX["MAL_OTH"]] = False
    mal = P[:, mal_mask].sum(1)
    risk = mal + P[:, PRE].sum(1)
    fast = P[:, fast_mask].sum(1)
    s = np.sort(P, 1)
    unc = ((s[:, -1] < UNCERTAIN_TOP) | ((s[:, -1] - s[:, -2]) < UNCERTAIN_GAP)) if use_uncertain else np.zeros(len(P), bool)
    mel_hit = (P[:, IDX["MEL"]] >= mel) if mel is not None else np.zeros(len(P), bool)
    if rule == "type":
        urgent = (fast >= fast_t) & ((risk >= R) | unc | mel_hit)
        near_u = np.abs(fast - fast_t)
    else:
        urgent = mal >= U
        near_u = np.abs(mal - U)
    lv = np.zeros(len(P), int)
    lv[(risk >= R) | mel_hit | unc] = 1
    lv[urgent] = 2
    border = (np.abs(risk - R) < BORDER_MARGIN) | (near_u < BORDER_MARGIN)
    return lv, border


def groups_of(y: np.ndarray):
    """Gerçek sınıf indeksleri -> (kötü huylu, kansere dönüşebilir, iyi huylu) maskeleri."""
    ym, yp = MAL[y], PRE[y]
    return ym, yp, ~(ym | yp)


def per1000(lv, y, mix=(0.08, 0.10)):
    """Doğrulama oranlarını poliklinik karışımına yeniden ağırlıklandırır (doğrudan standardizasyon)."""
    ym, yp, yb = groups_of(y)
    m, p = mix
    b = 1 - m - p
    ref = 1000 * (m * (lv[ym] >= 1).mean() + p * (lv[yp] >= 1).mean() + b * (lv[yb] >= 1).mean())
    pri = 1000 * (m * (lv[ym] == 2).mean() + p * (lv[yp] == 2).mean() + b * (lv[yb] == 2).mean())
    miss = 1000 * m * (lv[ym] == 0).mean()
    return {"referred_per_1000": ref, "priority_per_1000": pri, "missed_malignant_per_1000": miss}


def load_val(path: str = DEFAULT_VAL, mode: str = "hekim"):
    """val_ensemble_predictions.csv -> (kalibre olasılıklar, gerçek sınıf indeksleri). h_ = hekim, p_ = hasta sütunları."""
    import pandas as pd
    v = pd.read_csv(path)
    pre = {"hekim": "h_", "hasta": "p_"}[mode]
    return v[[pre + c for c in CLASSES]].values, v.label.map(IDX).values


def load_oof(oof_dir: str = DEFAULT_OOF, mode: str = "hekim"):
    """MILK10k 5 katlı CV out-of-fold tahminleri (5.240 lezyon) -> (ham topluluk olasılığı, y).
    Hekim: dermoskopik ve klinik ortalamaların eşit ağırlıklı ortalaması; hasta: iki klinik modelin ortalaması."""
    import pandas as pd
    def run(r):
        ids = pd.read_csv(os.path.join(oof_dir, r, f"val_ids_{r}.csv"))
        return ids, np.load(os.path.join(oof_dir, r, f"val_probs_{r}.npy"))
    ids, d1 = run("derm_efficientnet_b3")
    _, d2 = run("derm_tf_efficientnetv2_s")
    ids_c, c1 = run("clin_efficientnet_b3")
    _, c2 = run("clin_tf_efficientnetv2_s")
    assert (ids.lesion_id.values == ids_c.lesion_id.values).all()
    clin = (c1 + c2) / 2
    p = (0.5 * (d1 + d2) / 2 + 0.5 * clin) if mode == "hekim" else clin
    return p, ids.label.values.astype(int)


def macro_f1(y, pred, labels=None):
    from sklearn.metrics import f1_score
    return f1_score(y, pred, average="macro", labels=labels if labels is not None else list(range(K)), zero_division=0)


def ece(P, y, bins=10):
    """Beklenen kalibrasyon hatası: en yüksek olasılığın eşit genişlikteki kutularında |doğruluk - ortalama güven|."""
    conf, acc = P.max(1), P.argmax(1) == y
    e = 0.0
    for lo, hi in zip(np.linspace(0, 1, bins + 1)[:-1], np.linspace(0, 1, bins + 1)[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return e


def md_table(df, path, title=None, note=None):
    """Sonuç tablosunu Markdown olarak yazar (repoda .csv yasak; .gitignore)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf8") as f:
        if title:
            f.write(f"# {title}\n\n")
        f.write(df.to_markdown(index=False))
        f.write("\n")
        if note:
            f.write(f"\n{note}\n")
    print("yazıldı:", os.path.relpath(path, ROOT))
