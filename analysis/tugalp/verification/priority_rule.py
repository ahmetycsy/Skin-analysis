"""Türe göre öncelik kuralının (predictor.PRIORITY_RULE = "type") doğrulaması ve eski kuralla karşılaştırma.

Sorular: kaçırılan kanser değişiyor mu, öncelikli melanom kaç, hangi lezyonlar öncelikliden rutine geçiyor, toplam
öncelikli sevk ne kadar azalıyor? Ayrıca MAL_OTH'un kurala katkısı (yalnızca MEL + SCCKA ile ne olurdu) gösterilir.

Kullanım: python3 analysis/tugalp/verification/priority_rule.py [--val ~/Downloads/sonuclar/val_ensemble_predictions.csv]
Çıktı: analysis/tugalp/tablolar/verification/oncelik_kurali.md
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
    out = ["# Türe göre öncelik kuralı: doğrulama (1.048 lezyon, melanom güvenlik kuralı açık)", ""]
    for mode in ("hekim", "hasta"):
        P, y = C.load_val(a.val, mode)
        ym, yp, yb = C.groups_of(y)
        old, _ = C.triage(P, mode, rule="total")
        new, _ = C.triage(P, mode, rule="type")
        # yalnızca MEL + SCCKA (MAL_OTH katılmazsa) — açıklamadaki kısa tanımın sonucu
        fast2 = P[:, [C.IDX["MEL"], C.IDX["SCCKA"]]].sum(1)
        alt = np.where(old >= 1, 1, 0)
        alt[(fast2 >= C.PRIORITY_TYPE_T) & (old >= 1)] = 2
        mel, scc, bcc = y == C.IDX["MEL"], y == C.IDX["SCCKA"], y == C.IDX["BCC"]
        rows = []
        for name, lv in (("eski: kötü huylu toplamı ≥ %30", old), ("güncel: MEL+SCCKA+MAL_OTH ≥ %15", new),
                         ("yalnızca MEL+SCCKA ≥ %15", alt)):
            q = C.per1000(lv, y)
            rows.append({"kural": name, f"kaçırılan kanser (/{ym.sum()})": int((lv[ym] == 0).sum()),
                         "öncelikli melanom (/90)": int((lv[mel] == 2).sum()), "rutindeki melanom": int((lv[mel] == 1).sum()),
                         "rutindeki SCC (/95)": int((lv[scc] == 1).sum()), "öncelikli BCC %": round(100 * (lv[bcc] == 2).mean(), 1),
                         "iyi huylu öncelikli %": round(100 * (lv[yb] == 2).mean(), 1),
                         "öncelikli / 1.000": round(q["priority_per_1000"]), "sevk / 1.000": round(q["referred_per_1000"])})
        out += [f"## {mode} modu", "", pd.DataFrame(rows).to_markdown(index=False), ""]
        out += [f"- Melanom: eskiden öncelikli olmayıp şimdi öncelikli olan {int(((old[mel] < 2) & (new[mel] == 2)).sum())}, "
                f"eskiden öncelikli olup şimdi rutine düşen {int(((old[mel] == 2) & (new[mel] == 1)).sum())}.",
                f"- SCC: öncelikliden rutine düşen {int(((old[scc] == 2) & (new[scc] == 1)).sum())}, "
                f"rutinden önceliğe çıkan {int(((old[scc] == 1) & (new[scc] == 2)).sum())}.",
                f"- Kaçırılan (iyi huylu görünüm) sayısı iki kuralda aynı mı: {bool(((old == 0) == (new == 0)).all())} "
                "(kural yalnızca öncelikli / rutin ayrımını değiştirir).", ""]
    f = os.path.join(C.RESULTS, "verification", "oncelik_kurali.md")
    os.makedirs(os.path.dirname(f), exist_ok=True)
    open(f, "w", encoding="utf8").write("\n".join(out))
    print("yazıldı:", os.path.relpath(f, C.ROOT))


if __name__ == "__main__":
    main()
