"""Maliyet modeliyle en iyi eşikler (rapor Tablo 12, Ek D.9) — Ahmet'in threshold_sensitivity.py'sinden bağımsız kontrol.

Beklenen maliyet (hasta başına) = π_m·[c·P(kaçırıldı|kötü) + (c/20)·P(rutin|kötü)] + π_p·(c/4)·P(kaçırıldı|kansere dön.)
                                  + π_b·[2·P(öncelikli|iyi) + 1·P(rutin|iyi)]
U (öncelik) ve R (sevk) %5 adımlı ızgarada taranır; eski 'toplam' öncelik kuralı, melanom kuralı yok (Tablo 12 ile aynı).
Güncel 'tür' kuralı için ayrıca öncelik eşiği (MEL + SCCKA + MAL_OTH) taranır.

Kullanım: python3 analysis/tugalp/verification/cost_grid.py [--val ~/Downloads/sonuclar/val_ensemble_predictions.csv]
Çıktı: analysis/tugalp/tablolar/verification/maliyet_izgarasi.md
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as C  # noqa: E402

MIXES = {"düşük riskli (%5 / %10)": (0.05, 0.10), "tipik poliklinik (%8 / %10)": (0.08, 0.10), "sevk merkezi (%15 / %15)": (0.15, 0.15)}
CS = (20, 50, 100, 200)
GRID = np.round(np.arange(0.05, 0.96, 0.05), 2)


def cost(lv, y, c, m, p):
    ym, yp, yb = C.groups_of(y)
    b = 1 - m - p
    return (m * (c * (lv[ym] == 0).mean() + c / 20 * (lv[ym] == 1).mean()) + p * (c / 4 * (lv[yp] == 0).mean())
            + b * (2 * (lv[yb] == 2).mean() + (lv[yb] == 1).mean()))


def best(levels, y, c, m, p):
    # eşitlikte daha yüksek öncelik eşiği seçilir (daha az öncelikli sevk)
    return min(levels, key=lambda k: (round(cost(levels[k], y, c, m, p), 9), -k[0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", default=C.DEFAULT_VAL)
    a = ap.parse_args()
    P, y = C.load_val(a.val, "hekim")
    out = ["# Maliyet modeline göre en iyi eşikler (hekim modu, 1.048 doğrulama lezyonu)", ""]
    for rule, lab in (("total", "Eski kural: öncelik = kötü huylu toplamı ≥ U (rapor Tablo 12)"),
                      ("type", "Güncel kural: öncelik = MEL + SCCKA + MAL_OTH ≥ U ve sevk ediliyorsa")):
        levels = {}
        for U in GRID:
            for R in GRID:
                kw = {"U": U} if rule == "total" else {"fast_t": U}
                levels[(U, R)] = C.triage(P, "hekim", rule=rule, R=R, mel=None, **kw)[0]
        rows = []
        for mix, (m, p) in MIXES.items():
            row = {"hasta karışımı": mix}
            for c in CS:
                U, R = best(levels, y, c, m, p)
                row[f"c = {c}"] = f"U {U:.0%} / R {R:.0%}"
            rows.append(row)
        out += [f"## {lab}", "", pd.DataFrame(rows).to_markdown(index=False), ""]
    out += ["c = kaçırılan bir kötü huylu lezyonun, gereksiz bir rutin sevke göre maliyeti. Izgara %5 adımlı (5–95%).",
            "",
            "Not: Maliyet modeli kötü huylu türleri ayırmaz (rutine düşen bir BCC ile bir melanom aynı c/20 maliyetle sayılır). "
            "Bu yüzden 'tür' kuralının ızgara sonucu, kuralın asıl amacını (hızlı ilerleyen türleri öne almak) ölçmez; "
            "o kural için oncelik_kurali.md'deki melanom ve SCC sayılarına bakılmalıdır."]
    os.makedirs(os.path.join(C.RESULTS, "verification"), exist_ok=True)
    f = os.path.join(C.RESULTS, "verification", "maliyet_izgarasi.md")
    open(f, "w", encoding="utf8").write("\n".join(out))
    print("yazıldı:", os.path.relpath(f, C.ROOT))


if __name__ == "__main__":
    main()
