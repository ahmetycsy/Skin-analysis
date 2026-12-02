"""Dayanıklılık testi, 2. adım: koşul başına kararlılık ve doğruluk tabloları.

Her koşul, bozulmamış fotoğrafla karşılaştırılır:
  tanı değişti      = en olası sınıfı orijinalden farklı olan fotoğrafların payı
  yönlendirme değişti = yönlendirme seviyesi (iyi huylu görünüm / değerlendirme / öncelikli) farklı olanların payı
  Macro F1          = bozulmuş fotoğraflarda 6 PAD sınıfı üzerinden
  kaçırılan         = kötü huylu + kansere dönüşebilir lezyonlardan "iyi huylu görünüm" alanların payı (343 lezyon)
Yönlendirme, predictor.py'deki GÜNCEL kurala göre hesaplanır; karşılaştırma için eski "toplam" kuralı da yazılır
(rapor v2'deki Tablo 15 eski kuralla hesaplanmıştı).

Kullanım: python3 analysis/tugalp/robustness/analyze.py [--work ~/Downloads/sonuclar/robustness] [--model-dir models]
Çıktı: analysis/tugalp/tablolar/robustness/*.md ve robustness_summary.json
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as C  # noqa: E402

NAMES = {"orig": "Orijinal fotoğraf", "jpeg60": "JPEG sıkıştırma (kalite 60)", "dark": "Karanlık (%70 parlaklık)",
         "bright": "Parlak (%130)", "warm": "Sarı ışık", "cool": "Mavi ışık", "shift": "Lezyon merkezde değil",
         "zoom60_reflect": "Uzak, çevrede cilt (lezyon 0,6×)", "zoom40_reflect": "Çok uzak, çevrede cilt (0,4×)",
         "zoom60_fabric": "Uzak, arkada kumaş (0,6×)", "zoom40_fabric": "Çok uzak, arkada kumaş (0,4×)"}
OUT = os.path.join(C.RESULTS, "robustness")


def stats(P0, P, y, T, rule, n=None):
    n = n or len(P0)
    C0, C1, yy = C.calibrate(P0[:n], T), C.calibrate(P[:n], T), y[:n]
    l0, _ = C.triage(C0, "hasta", rule=rule)
    l1, b1 = C.triage(C1, "hasta", rule=rule)
    ym, yp, yb = C.groups_of(yy)
    risky = ym | yp
    labels = sorted(set(yy))
    return {"tanı değişti %": 100 * (C1.argmax(1) != C0.argmax(1)).mean(),
            "yönlendirme değişti %": 100 * (l1 != l0).mean(),
            "Macro F1 (6 sınıf)": f1_score(yy, C1.argmax(1), average="macro", labels=labels, zero_division=0),
            "kaçırılan riskli %": 100 * (l1[risky] == 0).mean(),
            "iyi huylu sevk %": 100 * (l1[yb] >= 1).mean(),
            "öncelikli %": 100 * (l1 == 2).mean(),
            "sınırda %": 100 * b1.mean(),
            "NV tahmini": int((C1.argmax(1) == C.IDX["NV"]).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=os.path.join(C.SONUC, "robustness"))
    ap.add_argument("--model-dir", default=C.DEFAULT_MODEL_DIR)
    a = ap.parse_args()
    T = C.temperature(a.model_dir, "hasta")
    keys = pd.read_csv(os.path.join(a.work, "pad_test_keys.csv"))
    y = keys.label.map(C.IDX).values if keys.label.dtype == object else keys.label.values.astype(int)
    P0 = np.load(os.path.join(a.work, "raw_orig.npy"))
    summary = {"n_photos": int(len(y)), "n_risky": int((C.MAL[y] | C.PRE[y]).sum()), "temperature": T,
               "current_rule": C.PRIORITY_RULE, "single": {}, "multiscale": {}}
    for rule in sorted({C.PRIORITY_RULE, "total"}, key=lambda r: r != C.PRIORITY_RULE):
        rows = []
        for c in NAMES:
            f = os.path.join(a.work, f"raw_{c}.npy")
            if os.path.exists(f):
                s = stats(P0, np.load(f), y, T, rule)
                rows.append({"koşul": NAMES[c], **{k: round(v, 3 if "F1" in k else 1) for k, v in s.items()}})
                summary["single"].setdefault(rule, {})[c] = s
        df = pd.DataFrame(rows)
        tag = "guncel_kural" if rule == C.PRIORITY_RULE else "eski_toplam_kurali"
        C.md_table(df, os.path.join(OUT, f"robustness_{tag}.md"),
                   f"Hasta modunun dayanıklılığı: 433 PAD-UFES-20 test fotoğrafı (öncelik kuralı: {rule})",
                   f"Riskli lezyon sayısı {summary['n_risky']}. Değişimler bozulmamış fotoğrafa göre. "
                   f"Sıcaklık T = {T:.4f} (model_config.json). Öncelik kuralı yalnızca 'yönlendirme değişti', "
                   "'öncelikli' ve 'sınırda' sütunlarını etkiler.")
    # üç ölçekli kırpma ortalaması: aynı alt kümede hem orijinal hem bozulmuş fotoğrafa uygulanır
    t0 = os.path.join(a.work, "tta_orig.npy")
    if os.path.exists(t0):
        T0 = np.load(t0)
        n = len(T0)
        rows = [{"koşul": NAMES["orig"], "n": n, **{f"{k} (tek)": round(v, 3 if "F1" in k else 1) for k, v in stats(P0, P0, y, T, C.PRIORITY_RULE, n).items() if k in ("Macro F1 (6 sınıf)", "kaçırılan riskli %", "iyi huylu sevk %")},
                 **{f"{k} (çok ölçekli)": round(v, 3 if "F1" in k else 1) for k, v in stats(T0, T0, y, T, C.PRIORITY_RULE, n).items() if k in ("Macro F1 (6 sınıf)", "kaçırılan riskli %", "iyi huylu sevk %")}}]
        C.md_table(pd.DataFrame(rows), os.path.join(OUT, "multiscale_orijinal.md"),
                   "Üç ölçekli kırpma ortalaması: bozulmamış fotoğraflarda bedeli",
                   "Çok ölçekli ortalama normal fotoğraflarda iyi huylu sevk oranını artırıyor; bu yüzden canlıya alınmadı.")
        rows = []
        for c in NAMES:
            fr, ft = os.path.join(a.work, f"raw_{c}.npy"), os.path.join(a.work, f"tta_{c}.npy")
            if c != "orig" and os.path.exists(fr) and os.path.exists(ft):
                s1, s2 = stats(P0, np.load(fr), y, T, C.PRIORITY_RULE, n), stats(T0, np.load(ft), y, T, C.PRIORITY_RULE, n)
                summary["multiscale"][c] = {"single": s1, "multiscale": s2}
                rows.append({"koşul": NAMES[c], "n": n,
                             "yönlendirme değişti % (tek)": round(s1["yönlendirme değişti %"], 1),
                             "yönlendirme değişti % (çok ölçekli)": round(s2["yönlendirme değişti %"], 1),
                             "tanı değişti % (tek)": round(s1["tanı değişti %"], 1),
                             "tanı değişti % (çok ölçekli)": round(s2["tanı değişti %"], 1),
                             "F1 (tek)": round(s1["Macro F1 (6 sınıf)"], 3), "F1 (çok ölçekli)": round(s2["Macro F1 (6 sınıf)"], 3)})
        C.md_table(pd.DataFrame(rows), os.path.join(OUT, "multiscale_bozulmus.md"),
                   f"Üç ölçekli kırpma ortalaması (1,0 / 0,75 / 0,5) bozulmuş fotoğraflarda (öncelik kuralı: {C.PRIORITY_RULE})",
                   "Tek = sitedeki tek görünüm; çok ölçekli = üç merkez kırpmanın ortalaması. Karşılaştırma her iki "
                   "yöntemde de kendi orijinal fotoğraf sonucuna göre yapılır.")
    json.dump(summary, open(os.path.join(OUT, "robustness_summary.json"), "w"), ensure_ascii=False, indent=1, default=float)
    print("yazıldı:", os.path.relpath(os.path.join(OUT, "robustness_summary.json"), C.ROOT))


if __name__ == "__main__":
    main()
