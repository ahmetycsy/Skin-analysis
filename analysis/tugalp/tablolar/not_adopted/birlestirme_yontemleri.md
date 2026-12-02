# Denenip benimsenmeyen: birleştirme yöntemleri (A1 dermoskopik B3 + A2 klinik B3, kat 0, 1.048 lezyon)

İç içe çapraz doğrulama: dış 5 kat × 3 tekrar, iç 3 kat. Her lezyonun tahmini o lezyonu görmemiş bir modelden gelir (postprocess_optim.py).

| variant                             |   macro_f1_mean |   macro_f1_sd_over_repeats |   accuracy |   macro_auc |
|:------------------------------------|----------------:|---------------------------:|-----------:|------------:|
| Average A1+A2 (no learning)         |          0.5194 |                     0      |     0.7424 |      0.8795 |
| Average + per-class thresholds      |          0.5022 |                     0.0079 |     0.7376 |      0.8776 |
| Average x metadata likelihood ratio |          0.5218 |                     0.0029 |     0.7443 |      0.8838 |
| LR: A1+A2 probabilities             |          0.4606 |                     0.0265 |     0.75   |      0.8848 |
| LR: A1+A2 probabilities + metadata  |          0.4586 |                     0.0083 |     0.7137 |      0.9259 |
| LR: metadata only                   |          0.2935 |                     0.0099 |     0.6298 |      0.8144 |

Karar: sade ortalama (öğrenme yok) korundu. Sınıf bazlı eşikler ve lojistik stacking Macro F1'i düşürdü; metadata olabilirlik oranı +0,002 ile gürültü düzeyinde kaldı.

## Sınıf bazında F1

| Unnamed: 0   |   Average A1+A2 (no learning) |   Average + per-class thresholds |   Average x metadata likelihood ratio |   LR: A1+A2 probabilities |   LR: A1+A2 probabilities + metadata |   LR: metadata only |
|:-------------|------------------------------:|---------------------------------:|--------------------------------------:|--------------------------:|-------------------------------------:|--------------------:|
| AKIEC        |                        0.4762 |                           0.4545 |                                0.5039 |                    0.4918 |                               0.4275 |              0.0588 |
| BCC          |                        0.8893 |                           0.8898 |                                0.8871 |                    0.888  |                               0.8628 |              0.7695 |
| BEN_OTH      |                        0.25   |                           0.2667 |                                0.25   |                    0.1333 |                               0.1333 |              0.2667 |
| BKL          |                        0.4928 |                           0.5044 |                                0.5049 |                    0.5134 |                               0.4808 |              0.0986 |
| DF           |                        0.4706 |                           0.5385 |                                0.4706 |                    0.7    |                               0.6364 |              0.1818 |
| INF          |                        0.5714 |                           0.4762 |                                0.5714 |                    0.2353 |                               0.25   |              0.1538 |
| MAL_OTH      |                        0      |                           0      |                                0      |                    0      |                               0      |              0      |
| MEL          |                        0.593  |                           0.5896 |                                0.5848 |                    0.568  |                               0.5424 |              0.4578 |
| NV           |                        0.7613 |                           0.7698 |                                0.7613 |                    0.7613 |                               0.74   |              0.7429 |
| SCCKA        |                        0.6087 |                           0.598  |                                0.6203 |                    0.6702 |                               0.6289 |              0.4556 |
| VASC         |                        0.6    |                           0.625  |                                0.6    |                    0.4706 |                               0.5882 |              0.2353 |
