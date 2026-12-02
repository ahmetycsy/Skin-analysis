"""Ara rapordaki doğrulama sayılarını val_ensemble_predictions.csv'den bağımsız olarak yeniden hesaplar.

Kontrol edilenler (rapor v2 bölüm/tablo): Tablo 8 (Macro F1, dengeli doğruluk, doğruluk, makro AUC, ECE), Tablo 9 ve Ek C
(sınıf bazlı duyarlılık, F1, AUC), Tablo 11 (sevk eşiği), Tablo 13 (melanom kuralı), Tablo 14 (A/B/C seçenekleri),
sınırda oranı, konformal kapsama ve melanom duyarlılığının Wilson aralığı. Formüller: rapor Ek D.

Kullanım: python3 analysis/tugalp/verification/verify_report.py [--val ~/Downloads/sonuclar/val_ensemble_predictions.csv]
          [--model-dir models]
Çıktı: analysis/tugalp/tablolar/verification/rapor_sayilari.md
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as C  # noqa: E402


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", default=C.DEFAULT_VAL)
    ap.add_argument("--model-dir", default=C.DEFAULT_MODEL_DIR)
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(a.model_dir, "model_config.json")))
    out = os.path.join(C.RESULTS, "verification")
    lines = ["# Ara rapor sayılarının bağımsız kontrolü (val_ensemble_predictions.csv, 1.048 lezyon)", ""]
    mode_rows, rule_rows = [], []
    for mode in ("hekim", "hasta"):
        P, y = C.load_val(a.val, mode)
        yh = P.argmax(1)
        ym, yp, yb = C.groups_of(y)
        tau = cfg["modes"][mode].get("conformal_include_if_prob_at_least")
        S = P >= tau if tau is not None else None
        if S is not None:
            S[np.arange(len(P)), yh] = True
        lo, hi = wilson(int((yh[y == C.IDX["MEL"]] == C.IDX["MEL"]).sum()), int((y == C.IDX["MEL"]).sum()))
        mode_rows.append({"mod": mode, "Macro F1": f1_score(y, yh, average="macro"), "dengeli doğruluk": balanced_accuracy_score(y, yh),
                          "doğruluk": accuracy_score(y, yh), "makro AUC": np.mean([roc_auc_score(y == k, P[:, k]) for k in range(C.K)]),
                          "ECE (10 kutu)": C.ece(P, y), "MEL duyarlılığı": recall_score(y == C.IDX["MEL"], yh == C.IDX["MEL"]),
                          "MEL Wilson %95": f"{lo:.2f}–{hi:.2f}",
                          "konformal kapsama": S[np.arange(len(P)), y].mean() if S is not None else np.nan,
                          "ort. küme boyutu": S.sum(1).mean() if S is not None else np.nan})
        for rule in ("total", "type"):
            for mel_lbl, mel in (("kapalı", None), ("açık", "default")):
                lv, b = C.triage(P, mode, rule=rule, mel=mel)
                rule_rows.append({"mod": mode, "öncelik kuralı": rule, "melanom kuralı": mel_lbl,
                                  "kötü huylu sevk %": 100 * (lv[ym] >= 1).mean(), "kaçırılan kötü huylu": int((lv[ym] == 0).sum()),
                                  "kaçırılan melanom": int((lv[y == C.IDX["MEL"]] == 0).sum()),
                                  "iyi huylu sevk %": 100 * (lv[yb] >= 1).mean(), "iyi huylu öncelikli %": 100 * (lv[yb] == 2).mean(),
                                  "öncelikli melanom": int((lv[y == C.IDX["MEL"]] == 2).sum()), "sınırda %": 100 * b.mean(),
                                  "sevk / 1.000": round(C.per1000(lv, y)["referred_per_1000"]), "öncelikli / 1.000": round(C.per1000(lv, y)["priority_per_1000"])})
    lines += ["## Model metrikleri (Tablo 8, 13; Ek D.5, D.11)", "", pd.DataFrame(mode_rows).round(4).to_markdown(index=False), ""]
    lines += ["## Yönlendirme (Tablo 13–14; eski 'total' ve güncel 'type' öncelik kuralı)", "",
              pd.DataFrame(rule_rows).round(1).to_markdown(index=False), "",
              f"n = {len(y)}; kötü huylu {int(C.groups_of(y)[0].sum())}, kansere dönüşebilir {int(C.groups_of(y)[1].sum())}, "
              f"iyi huylu {int(C.groups_of(y)[2].sum())}, melanom {int((y == C.IDX['MEL']).sum())}. "
              "Binde değerler poliklinik karışımına (%8 kötü huylu / %10 kansere dönüşebilir) göre yeniden ağırlıklıdır (Ek D.8).", ""]
    # Tablo 9 / Ek C: sınıf bazlı
    P, y = C.load_val(a.val, "hekim")
    yh = P.argmax(1)
    pc = pd.DataFrame({"sınıf": C.CLASSES, "n": np.bincount(y, minlength=C.K), "duyarlılık": recall_score(y, yh, average=None, labels=range(C.K)),
                       "F1": f1_score(y, yh, average=None, labels=range(C.K)),
                       "ROC-AUC": [roc_auc_score(y == k, P[:, k]) for k in range(C.K)]}).round(3)
    lines += ["## Sınıf bazlı, hekim modu (Tablo 9, Ek C)", "", pc.to_markdown(index=False), ""]
    # Tablo 11: sevk eşiği R (eski öncelik kuralı, melanom kuralı yok)
    t11 = []
    for R in (0.10, 0.15, 0.20, 0.25, 0.30):
        lv, _ = C.triage(P, "hekim", rule="total", R=R, mel=None)
        ym, yp, yb = C.groups_of(y)
        q = C.per1000(lv, y)
        t11.append({"R": f"{R:.0%}", "kötü huylu sevk %": 100 * (lv[ym] >= 1).mean(), "kaçırılan kötü huylu / 1.000": q["missed_malignant_per_1000"],
                    "sevk / 1.000": q["referred_per_1000"],
                    "iyi huylu sevk %": 100 * (lv[yb] >= 1).mean()})
    lines += ["## Sevk eşiği (Tablo 11; U = %30, melanom kuralı yok)", "", pd.DataFrame(t11).round(1).to_markdown(index=False), ""]
    os.makedirs(out, exist_ok=True)
    open(os.path.join(out, "rapor_sayilari.md"), "w", encoding="utf8").write("\n".join(lines))
    print("yazıldı:", os.path.relpath(os.path.join(out, "rapor_sayilari.md"), C.ROOT))


if __name__ == "__main__":
    main()
