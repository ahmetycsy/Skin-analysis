# Denenip benimsenmeyen: MAL_OTH tek başına yönlendirmeyi tetiklemesin

| mod   | öncelik kuralı   | sürüm         |   kaçırılan riskli (/752) |   iyi huylu sevk % |   iyi huylu öncelikli % |   kararı değişen vaka |
|:------|:-----------------|:--------------|--------------------------:|-------------------:|------------------------:|----------------------:|
| hasta | total            | güncel        |                        19 |               59.5 |                    44.3 |                     0 |
| hasta | total            | MAL_OTH hariç |                        21 |               58.1 |                    41.2 |                    23 |
| hasta | type             | güncel        |                        19 |               59.5 |                    39.2 |                     0 |
| hasta | type             | MAL_OTH hariç |                        21 |               58.1 |                    34.5 |                    65 |
| hekim | total            | güncel        |                         9 |               51   |                    31.1 |                     0 |
| hekim | total            | MAL_OTH hariç |                        10 |               48   |                    29.7 |                    20 |
| hekim | type             | güncel        |                         9 |               51   |                    26.4 |                     0 |
| hekim | type             | MAL_OTH hariç |                        10 |               48   |                    23.3 |                    39 |

- hasta: MAL_OTH olmayan lezyonlarda MAL_OTH olasılığı medyan %3.1, 90. yüzdelik %6.8, 95. yüzdelik %8.5; doğrulamada gerçek MAL_OTH sayısı 2.
- hekim: MAL_OTH olmayan lezyonlarda MAL_OTH olasılığı medyan %2.7, 90. yüzdelik %5.4, 95. yüzdelik %6.7; doğrulamada gerçek MAL_OTH sayısı 2.

Karar: benimsenmedi. Kazanç (daha az iyi huylu sevk) küçük, bedeli (daha fazla kaçırılan riskli lezyon) güvenlik açısından kabul edilemez. Yönlendirme dalgalanmasının asıl kaynağı çekim koşulu (robustness/ sonuçları).