"""Denenip benimsenmeyen kural: "diğer kötü huylu" (MAL_OTH) tek başına sevk / öncelik tetiklemesin.

Neden denendi: sitede aynı benin iki fotoğrafı farklı yönlendirme aldı; fark büyük ölçüde MAL_OTH olasılığından geliyordu
(eğitimde yalnızca 9 lezyon, F1 = 0). Kural: MAL_OTH olasılığı kötü huylu toplamına ve hızlı tür toplamına hiç katılmaz.
Sonuç: iyi huylu sevkleri çok az azaltıyor ama riskli lezyon kaçırmayı artırıyor; sorun kuralda değil, aynı lezyonun farklı
çekimde farklı olasılık almasında (bkz. robustness/). Bu yüzden benimsenmedi.

Kullanım: python3 analysis/tugalp/not_adopted/maloth_rule.py [--val ~/Downloads/sonuclar/val_ensemble_predictions.csv]
Çıktı: analysis/tugalp/tablolar/not_adopted/maloth_kurali.md
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", default=C.DEFAULT_VAL)
    a = ap.parse_args()
    rows, notes = [], []
    for mode in ("hasta", "hekim"):
        P, y = C.load_val(a.val, mode)
        ym, yp, yb = C.groups_of(y)
        risky = ym | yp
        non = y != C.IDX["MAL_OTH"]
        q50, q90, q95 = np.percentile(P[non, C.IDX["MAL_OTH"]], [50, 90, 95])
        notes.append(f"- {mode}: MAL_OTH olmayan lezyonlarda MAL_OTH olasılığı medyan %{100 * q50:.1f}, "
                     f"90. yüzdelik %{100 * q90:.1f}, 95. yüzdelik %{100 * q95:.1f}; doğrulamada gerçek MAL_OTH sayısı {int((~non).sum())}.")
        for rule in ("total", "type"):
            base, _ = C.triage(P, mode, rule=rule)
            excl, _ = C.triage(P, mode, rule=rule, exclude_maloth_alone=True)
            for name, lv in (("güncel", base), ("MAL_OTH hariç", excl)):
                rows.append({"mod": mode, "öncelik kuralı": rule, "sürüm": name,
                             f"kaçırılan riskli (/{risky.sum()})": int((lv[risky] == 0).sum()),
                             "iyi huylu sevk %": round(100 * (lv[yb] >= 1).mean(), 1),
                             "iyi huylu öncelikli %": round(100 * (lv[yb] == 2).mean(), 1),
                             "kararı değişen vaka": int((base != excl).sum()) if name != "güncel" else 0})
    f = os.path.join(C.RESULTS, "not_adopted", "maloth_kurali.md")
    os.makedirs(os.path.dirname(f), exist_ok=True)
    open(f, "w", encoding="utf8").write("\n".join([
        "# Denenip benimsenmeyen: MAL_OTH tek başına yönlendirmeyi tetiklemesin", "",
        pd.DataFrame(rows).to_markdown(index=False), "", *notes, "",
        "Karar: benimsenmedi. Kazanç (daha az iyi huylu sevk) küçük, bedeli (daha fazla kaçırılan riskli lezyon) güvenlik "
        "açısından kabul edilemez. Yönlendirme dalgalanmasının asıl kaynağı çekim koşulu (robustness/ sonuçları)."]))
    print("yazıldı:", os.path.relpath(f, C.ROOT))


if __name__ == "__main__":
    main()
