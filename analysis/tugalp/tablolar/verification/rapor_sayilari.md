# Ara rapor sayılarının bağımsız kontrolü (val_ensemble_predictions.csv, 1.048 lezyon)

## Model metrikleri (Tablo 8, 13; Ek D.5, D.11)

| mod   |   Macro F1 |   dengeli doğruluk |   doğruluk |   makro AUC |   ECE (10 kutu) |   MEL duyarlılığı | MEL Wilson %95   |   konformal kapsama |   ort. küme boyutu |
|:------|-----------:|-------------------:|-----------:|------------:|----------------:|------------------:|:-----------------|--------------------:|-------------------:|
| hekim |     0.5941 |             0.5795 |     0.8006 |      0.9323 |          0.0209 |            0.6556 | 0.55–0.75        |              0.9046 |             1.4618 |
| hasta |     0.496  |             0.5095 |     0.7242 |      0.8619 |          0.0376 |            0.6111 | 0.51–0.71        |              0.9065 |             2.2366 |

## Yönlendirme (Tablo 13–14; eski 'total' ve güncel 'type' öncelik kuralı)

| mod   | öncelik kuralı   | melanom kuralı   |   kötü huylu sevk % |   kaçırılan kötü huylu |   kaçırılan melanom |   iyi huylu sevk % |   iyi huylu öncelikli % |   öncelikli melanom |   sınırda % |   sevk / 1.000 |   öncelikli / 1.000 |
|:------|:-----------------|:-----------------|--------------------:|-----------------------:|--------------------:|-------------------:|------------------------:|--------------------:|------------:|---------------:|--------------------:|
| hekim | total            | kapalı           |                98   |                     14 |                  12 |               44.6 |                    31.1 |                  73 |         7.6 |            544 |                 381 |
| hekim | total            | açık             |                98.7 |                      9 |                   7 |               51   |                    31.1 |                  73 |         7.6 |            597 |                 381 |
| hekim | type             | kapalı           |                98   |                     14 |                  12 |               44.6 |                    23.3 |                  72 |        13.7 |            544 |                 260 |
| hekim | type             | açık             |                98.7 |                      9 |                   7 |               51   |                    26.4 |                  75 |        13.7 |            597 |                 285 |
| hasta | total            | kapalı           |                97.1 |                     20 |                  13 |               58.1 |                    44.3 |                  72 |         9.9 |            653 |                 515 |
| hasta | total            | açık             |                97.4 |                     18 |                  11 |               59.5 |                    44.3 |                  72 |         9.9 |            664 |                 515 |
| hasta | type             | kapalı           |                97.1 |                     20 |                  13 |               58.1 |                    37.8 |                  73 |        19.7 |            653 |                 393 |
| hasta | type             | açık             |                97.4 |                     18 |                  11 |               59.5 |                    39.2 |                  75 |        19.7 |            664 |                 404 |

n = 1048; kötü huylu 691, kansere dönüşebilir 61, iyi huylu 296, melanom 90. Binde değerler poliklinik karışımına (%8 kötü huylu / %10 kansere dönüşebilir) göre yeniden ağırlıklıdır (Ek D.8).

## Sınıf bazlı, hekim modu (Tablo 9, Ek C)

| sınıf   |   n |   duyarlılık |    F1 |   ROC-AUC |
|:--------|----:|-------------:|------:|----------:|
| AKIEC   |  61 |        0.525 | 0.615 |     0.947 |
| BCC     | 504 |        0.95  | 0.909 |     0.965 |
| BEN_OTH |   9 |        0.222 | 0.286 |     0.754 |
| BKL     | 109 |        0.477 | 0.539 |     0.879 |
| DF      |  10 |        0.9   | 0.9   |     0.999 |
| INF     |  10 |        0.3   | 0.333 |     0.981 |
| MAL_OTH |   2 |        0     | 0     |     0.844 |
| MEL     |  90 |        0.656 | 0.686 |     0.948 |
| NV      | 149 |        0.872 | 0.85  |     0.983 |
| SCCKA   |  95 |        0.695 | 0.68  |     0.957 |
| VASC    |   9 |        0.778 | 0.737 |     0.998 |

## Sevk eşiği (Tablo 11; U = %30, melanom kuralı yok)

| R   |   kötü huylu sevk % |   kaçırılan kötü huylu / 1.000 |   sevk / 1.000 |   iyi huylu sevk % |
|:----|--------------------:|-------------------------------:|---------------:|-------------------:|
| 10% |                99   |                            0.8 |          675.1 |               60.5 |
| 15% |                98.6 |                            1.2 |          588.8 |               50   |
| 20% |                98   |                            1.6 |          544.1 |               44.6 |
| 25% |                97.7 |                            1.9 |          496.2 |               39.2 |
| 30% |                97   |                            2.4 |          459.6 |               34.8 |
