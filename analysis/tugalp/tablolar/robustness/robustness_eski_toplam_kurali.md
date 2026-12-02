# Hasta modunun dayanıklılığı: 433 PAD-UFES-20 test fotoğrafı (öncelik kuralı: total)

| koşul                            |   tanı değişti % |   yönlendirme değişti % |   Macro F1 (6 sınıf) |   kaçırılan riskli % |   iyi huylu sevk % |   öncelikli % |   sınırda % |   NV tahmini |
|:---------------------------------|-----------------:|------------------------:|---------------------:|---------------------:|-------------------:|--------------:|------------:|-------------:|
| Orijinal fotoğraf                |              0   |                     0   |                0.668 |                  0.3 |               26.7 |          55.2 |         7.4 |           52 |
| JPEG sıkıştırma (kalite 60)      |              4.8 |                     6.5 |                0.676 |                  0.6 |               28.9 |          53.6 |         6.2 |           54 |
| Karanlık (%70 parlaklık)         |              5.5 |                     4.6 |                0.658 |                  0.3 |               26.7 |          53.8 |         6.2 |           49 |
| Sarı ışık                        |             11.3 |                     7.2 |                0.621 |                  0.6 |               26.7 |          52.2 |         6.2 |           48 |
| Lezyon merkezde değil            |             14.1 |                     9.9 |                0.666 |                  0.3 |               25.6 |          58   |         6.2 |           51 |
| Uzak, çevrede cilt (lezyon 0,6×) |             22.6 |                    20.3 |                0.602 |                  0.6 |               42.2 |          41.3 |         8.5 |           43 |
| Uzak, arkada kumaş (0,6×)        |             46.7 |                    32.3 |                0.379 |                 10.2 |               42.2 |          60.3 |        19.4 |          141 |
| Çok uzak, arkada kumaş (0,4×)    |             66.7 |                    45.5 |                0.184 |                 24.8 |               28.9 |          45.3 |        25.2 |          241 |

Riskli lezyon sayısı 343. Değişimler bozulmamış fotoğrafa göre. Sıcaklık T = 0.7627 (model_config.json). Öncelik kuralı yalnızca 'yönlendirme değişti', 'öncelikli' ve 'sınırda' sütunlarını etkiler.
