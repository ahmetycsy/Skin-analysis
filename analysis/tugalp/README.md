# analysis/tugalp: dayanıklılık testi, rapor doğrulaması, denenip benimsenmeyen yöntemler

Bu klasör ara rapordaki (progress report v2) üç sözün karşılığıdır:

1. **Ek B:** "Dayanıklılık testi scriptleri repoya eklenecek."
2. **Rapordaki sayıların bağımsız kontrolü:** Raporun her sayısı, Ahmet'in scriptlerinden ayrı bir kodla yeniden hesaplanır.
3. **Ek D.16:** "Denenip benimsenmeyen yöntemlerin karşılaştırmaları final raporda tam verilecek."

**Sitedeki hesapla birebir aynı:**
- Ön işleme ve model yükleme `gradcam.py`'den alınır.
- Topluluk ortalaması ve sıcaklık ölçekleme `predictor.RealPredictor` ile aynı formülle yapılır.
- Yönlendirme `app.assess` ile aynı kuraldır. Eşikler `predictor.py`'den okunur; orada bir eşik değişirse buradaki sonuçlar da yeni kuralla hesaplanır.

**Veri politikası:**
- Model ağırlıkları, MILK10k verisi ve lezyon bazlı tahminler repoya girmez (`.gitignore`, CC BY-NC).
- `tablolar/` altında yalnızca özet tablolar (`.md`, `.json`) ve PAD-UFES-20 örnek görselleri (CC BY 4.0, Pacheco vd. 2020) bulunur.

## Klasörler

| Yol | Ne yapar | Rapordaki yeri |
|---|---|---|
| `common.py` | Model yükleme, kalibrasyon, `app.assess` ile aynı yönlendirme kuralı, ortak metrikler | Ek D.1–D.8 |
| `robustness/perturb.py` | 433 PAD-UFES-20 test fotoğrafını 8 koşulda bozar, hasta modundan geçirir; `--tta` ile üç ölçekli kırpma | Bölüm 6.5, Tablo 15 |
| `robustness/analyze.py` | Koşul başına tanı / yönlendirme değişimi, Macro F1, kaçırılan riskli lezyon | Tablo 15 |
| `robustness/cam_background.py` | Uzak çekimde Grad-CAM ısısının ne kadarının kumaşa düştüğü | Bölüm 6.5 |
| `verification/verify_report.py` | Tablo 8, 9, 11, 13, 14; sınırda oranı, konformal kapsama, Wilson aralığı | Bölüm 6.2–6.4 |
| `verification/cost_grid.py` | Maliyet modeliyle en iyi eşikler | Tablo 12, Ek D.9 |
| `verification/priority_rule.py` | Türe göre öncelik kuralı ile eski kuralın karşılaştırması | Bölüm 6.4 |
| `not_adopted/logit_adjustment.py` | Sınıf sıklığı düzeltmesi (iç içe CV) | Ek D.16 |
| `not_adopted/maloth_rule.py` | "Diğer kötü huylu" tek başına yönlendirmeyi tetiklemesin kuralı | Ek D.16 |
| `not_adopted/postprocess_optim.py` | Stacking, sınıf bazlı eşikler, metadata olabilirlik oranı | Bölüm 6.3, Ek D.13 |
| `cv/cv_summary.py` | 5 katlı CV'yi birleştirir; out-of-fold tahminleri ve sıcaklık / konformal girdilerini üretir | Ek D.4–D.5 |
| `../../kaggle/milk10k_train_cv.ipynb` | MILK10k 5 katlı CV eğitimi (kat 1–4; kat 0 = `milk10k_train.ipynb`) | Ek D.13 |

Üç ölçekli kırpma ortalaması ayrı bir script değildir: `robustness/perturb.py --tta` ile çalışır.

## Girdiler

Hepsi Ahmet'in scriptleriyle aynı yerde, `~/Downloads/sonuclar/` altında. Her script `--...` seçenekleriyle başka bir klasör de alabilir.

| Girdi | Varsayılan yol | Nereden gelir |
|---|---|---|
| Model ağırlıkları + `model_config.json` | `models/` (repo, gitignore'da) | Hugging Face'teki gizli model reposu (sitedekiyle aynı dosyalar) |
| PAD test fotoğrafları ve tahminleri | `~/Downloads/sonuclar/pad/` | Kaggle `pad_clin_train` notebook'unun `pad_clin_sonuclar.zip` çıktısı |
| v3 doğrulama tahminleri | `~/Downloads/sonuclar/val_ensemble_predictions.csv` | `analysis/val_predictions.py` (+ `update_val_with_pad/isic.py`) |
| MILK10k CV girdileri | `~/Downloads/sonuclar/cv_girdi/kat0/<run>/`, `cv_girdi/cv/<run>/` | Kaggle'da kat 0 ve `milk10k_train_cv.ipynb` (4 model × kat 1–4) çıktıları |
| MILK10k OOF tahminleri | `~/Downloads/sonuclar/cv_ozet/oof/` | `cv/cv_summary.py` çıktısı |

## Çalıştırma (repo kökünden, CPU yeterli)

```bash
# 1) Dayanıklılık testi (~25 dk + üç ölçekli kırpma için ~30 dk)
python3 analysis/tugalp/robustness/perturb.py --all
python3 analysis/tugalp/robustness/perturb.py --tta --n 250 orig zoom60_fabric zoom40_fabric warm
python3 analysis/tugalp/robustness/analyze.py
python3 analysis/tugalp/robustness/cam_background.py

# 2) Rapor sayılarının kontrolü (saniyeler)
python3 analysis/tugalp/verification/verify_report.py
python3 analysis/tugalp/verification/cost_grid.py
python3 analysis/tugalp/verification/priority_rule.py

# 3) Denenip benimsenmeyenler
python3 analysis/tugalp/cv/cv_summary.py                # OOF tahminlerini üretir (bir kez)
python3 analysis/tugalp/not_adopted/logit_adjustment.py
python3 analysis/tugalp/not_adopted/maloth_rule.py
```

Ek paket gerekmez: `requirements.txt` + `tabulate` (pandas `to_markdown` için; `pip install tabulate`).

## Sonuçların özeti (2 Aralık 2026, repo `527e4ad`, sitedeki modeller)

### Dayanıklılık (`tablolar/robustness/`)

- **Asıl sorun çerçeveleme.** Lezyon karede küçük kalıp arkada kumaş görününce:
  - en olası sınıf fotoğrafların %47–67'sinde değişiyor,
  - Macro F1 0,67'den 0,18–0,38'e düşüyor,
  - tahminler "ben (NV)" yönüne kayıyor,
  - riskli lezyonların %10–25'i "iyi huylu görünüm" alıyor.
- **Işık ve JPEG etkisi küçük.** Tanı %5–11 oranında değişiyor.
- **Güncel öncelik kuralıyla ("type") yönlendirme değişimi biraz arttı.** Bunun nedeni, normal fotoğrafların %19'unun hızlı tür eşiğine 5 puandan yakın olması (eski kuralda %7).

  | Koşul | Eski kural (rapor Tablo 15) | Güncel kural |
  |---|---|---|
  | JPEG | %6,5 | %8,3 |
  | Sarı ışık | %7,2 | %11,1 |
  | Merkez dışı | %9,9 | %14,1 |
  | Uzak, kumaş | %32,3 | %33,0 |

  Rapor Tablo 15 eski kuralla hesaplandı; final raporda güncel kuralın tablosu (`robustness_guncel_kural.md`) kullanılmalı.
- **Grad-CAM (28 Kasım'daki `gradcam_flip`, son blok):** Uzak çekimde en sıcak nokta hiçbir fotoğrafta kumaşta değil. Isının kumaşa düşen payı 0,6× ölçekte %19,5, 0,4× ölçekte %46,9. Eski Grad-CAM'de en sıcak nokta fotoğrafların yaklaşık üçte birinde kumaştaydı. Rapordaki "yaklaşık üçte bir" cümlesi eski sürüme aittir.
- **Üç ölçekli kırpma ortalaması:** Uzak çekimde yönlendirme değişimini %35'ten %18'e indiriyor. Ama normal fotoğraflarda iyi huylu sevk oranını %22'den %30'a çıkarıyor ve hesap süresi 3 katına çıkıyor. Bu yüzden benimsenmedi.

### Rapor sayıları (`tablolar/verification/`)

Tablo 8, 9, 11, 12, 13 ve 14'ün eski kuralla hesaplanmış değerleri birebir tutuyor. Ayrıntılar:
- Hasta modu ECE (10 kutu): **0,038**.
- Konformal kapsama: %90,5 (hekim) ve %90,7 (hasta).
- Güncel tür kuralı (hekim modu): kaçırılan kanser 9/691 (değişmiyor), öncelikli melanom 75/90, 1.000 hastada öncelikli sevk 381 → 285.
  - Bu sonuç MAL_OTH da toplama katıldığı için çıkıyor. Yalnızca MEL + SCCKA olsaydı 71/90 ve 258 olurdu.
  - Kural 6 melanomu önceliğe alıyor, 4 melanomu rutine düşürüyor. SCC'lerden 10'u öncelikten rutine iniyor.
- **Sınırda oranı güncel kuralla arttı:** hekim modunda %7,6 → %13,7, hasta modunda %9,9 → %19,7. `app.py`'deki yorum ve raporda geçen %7,6 / %9,9 eski kurala ait.

### Denenip benimsenmeyenler (`tablolar/not_adopted/`)

- **Sınıf sıklığı düzeltmesi:** İç içe CV hemen her katta τ = 0'ı (düzeltme yok) seçiyor. Hekim modunda Macro F1 0,545 → 0,535, hasta modunda değişmiyor. Sitedeki modellerde τ = 0,3 kullanılırsa Macro F1 0,594 → 0,581'e düşüyor.
- **MAL_OTH kuralı:** İyi huylu sevk %59,5 → %58,1'e iniyor (hasta modu), ama kaçırılan riskli lezyon 19 → 21'e çıkıyor.
- **Stacking ve sınıf bazlı eşikler:** Sade ortalamadan kötü (0,519'a karşı 0,461 / 0,502). Metadata olabilirlik oranı +0,002 ile gürültü düzeyinde.
