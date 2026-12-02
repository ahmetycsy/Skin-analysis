"""Denenip benimsenmeyen yöntem: sınıf sıklığı düzeltmesi (post-hoc logit adjustment).

Fikir: model sık görülen sınıflara (BCC %48) yatkın; tahminden önce her sınıfın olasılığı eğitimdeki sıklığının τ'ıncı
kuvvetine bölünür:  p_k(düz) ∝ p_k / π_k^τ   (log uzayında: log p_k − τ · log π_k).  τ = 0 düzeltme yok demektir.
Nadir sınıfları öne çıkarıp Macro F1'i artırması beklenir; ama kötü huylu (çoğunlukla BCC) duyarlılığını düşürebilir.

Değerlendirme (seçim yanlılığı olmadan):
  1) MILK10k 5 katlı CV out-of-fold tahminleri (5.240 lezyon, eski MILK10k modelleri). τ, iç içe çapraz doğrulamayla
     seçilir: 5 dış katın her birinde τ diğer 4 katta Macro F1'i en büyütecek şekilde seçilir ve dışarıda kalan katta ölçülür.
  2) v3 doğrulama kümesi (1.048 lezyon, sitedeki modeller): MILK10k sıklıkları ve 1)'de seçilen τ ile.
Sıcaklık ölçekleme argmax'ı değiştirmez ama yönlendirmeyi değiştirir; bu yüzden düzeltme kalibre olasılığa uygulanır.

Kullanım: python3 analysis/tugalp/not_adopted/logit_adjustment.py [--oof ~/Downloads/sonuclar/cv_ozet/oof]
          [--val ~/Downloads/sonuclar/val_ensemble_predictions.csv] [--model-dir models]
Çıktı: analysis/tugalp/tablolar/not_adopted/sinif_sikligi_duzeltmesi.md
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as C  # noqa: E402

TAUS = np.round(np.arange(0, 1.51, 0.1), 2)


def adjust(P, prior, tau):
    z = np.log(P + 1e-9) - tau * np.log(prior)
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def summary(P, y, mode):
    ym, yp, yb = C.groups_of(y)
    lv, _ = C.triage(P, mode)
    mel = y == C.IDX["MEL"]
    return {"Macro F1": C.macro_f1(y, P.argmax(1)), "doğruluk": (P.argmax(1) == y).mean(),
            "MEL duyarlılığı": (P.argmax(1)[mel] == C.IDX["MEL"]).mean(),
            "kaçırılan kötü huylu": int((lv[ym] == 0).sum()), "iyi huylu sevk %": 100 * (lv[yb] >= 1).mean()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", default=C.DEFAULT_OOF)
    ap.add_argument("--val", default=C.DEFAULT_VAL)
    ap.add_argument("--model-dir", default=C.DEFAULT_MODEL_DIR)
    a = ap.parse_args()
    lines = ["# Denenip benimsenmeyen: sınıf sıklığı düzeltmesi (logit adjustment)", ""]
    chosen = {}
    for mode in ("hekim", "hasta"):
        raw, y = C.load_oof(a.oof, mode)
        P = C.calibrate(raw, C.temperature(a.model_dir, mode))
        prior = np.bincount(y, minlength=C.K) / len(y)
        # τ taraması (bilgi amaçlı; aynı veride seçildiği için iyimser)
        scan = pd.DataFrame([{"τ": t, **summary(adjust(P, prior, t), y, mode)} for t in TAUS])
        # iç içe CV: τ dış katın dışında seçilir
        pred = np.zeros(len(y), int)
        picks = []
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=42).split(P, y):
            ptr = np.bincount(y[tr], minlength=C.K) / len(tr)
            t = max(TAUS, key=lambda t: (C.macro_f1(y[tr], adjust(P[tr], ptr, t).argmax(1)), -t))
            picks.append(float(t))
            pred[te] = adjust(P[te], ptr, t).argmax(1)
        base = C.macro_f1(y, P.argmax(1))
        nested = C.macro_f1(y, pred)
        chosen[mode] = float(np.median(picks))
        lines += [f"## {mode} modu, MILK10k 5 katlı CV (5.240 lezyon)", "",
                  f"- Düzeltmesiz Macro F1: **{base:.4f}**",
                  f"- İç içe CV ile seçilen τ (katlarda): {picks}; düzeltmeli Macro F1: **{nested:.4f}** (fark {nested - base:+.4f})", "",
                  "τ taraması (aynı veride, iyimser):", "", scan.round({"Macro F1": 4, "doğruluk": 4, "MEL duyarlılığı": 4, "iyi huylu sevk %": 1}).to_markdown(index=False), ""]
    # v3 doğrulama (sitedeki modeller), MILK10k sıklıklarıyla
    _, yo = C.load_oof(a.oof, "hekim")
    prior = np.bincount(yo, minlength=C.K) / len(yo)
    rows = []
    for mode in ("hekim", "hasta"):
        P, y = C.load_val(a.val, mode)
        for t in sorted({0.0, chosen[mode], 0.3, 0.5}):
            rows.append({"mod": mode, "τ": t, **summary(adjust(P, prior, t), y, mode)})
    lines += ["## v3 doğrulama kümesi (1.048 lezyon, sitedeki modeller)", "",
              pd.DataFrame(rows).round({"Macro F1": 4, "doğruluk": 4, "MEL duyarlılığı": 4, "iyi huylu sevk %": 1}).to_markdown(index=False), "",
              "Karar: benimsenmedi. İç içe çapraz doğrulama hemen her katta τ = 0'ı (düzeltme yok) seçiyor ve düzeltme "
              "Macro F1'i artırmıyor; τ büyüdükçe doğruluk ve melanom duyarlılığı düşüyor. Olası neden: eğitim zaten "
              "1/√n sınıf ağırlıklarıyla yapıldığı için sınıf sıklığı kısmen düzeltilmiş durumda."]
    f = os.path.join(C.RESULTS, "not_adopted", "sinif_sikligi_duzeltmesi.md")
    os.makedirs(os.path.dirname(f), exist_ok=True)
    open(f, "w", encoding="utf8").write("\n".join(lines))
    print("yazıldı:", os.path.relpath(f, C.ROOT))


if __name__ == "__main__":
    main()
