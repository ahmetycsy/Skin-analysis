# Hasta modunun dayanıklılığı: 433 PAD-UFES-20 test fotoğrafı (öncelik kuralı: type)

| koşul                            |   tanı değişti % |   yönlendirme değişti % |   Macro F1 (6 sınıf) |   kaçırılan riskli % |   iyi huylu sevk % |   öncelikli % |   sınırda % |   NV tahmini |
|:---------------------------------|-----------------:|------------------------:|---------------------:|---------------------:|-------------------:|--------------:|------------:|-------------:|
| Orijinal fotoğraf                |              0   |                     0   |                0.668 |                  0.3 |               26.7 |          25.9 |        19.2 |           52 |
| JPEG sıkıştırma (kalite 60)      |              4.8 |                     8.3 |                0.676 |                  0.6 |               28.9 |          27.5 |        18.2 |           54 |
| Karanlık (%70 parlaklık)         |              5.5 |                     7.2 |                0.658 |                  0.3 |               26.7 |          25.9 |        19.9 |           49 |
| Sarı ışık                        |             11.3 |                    11.1 |                0.621 |                  0.6 |               26.7 |          22.2 |        16.9 |           48 |
| Lezyon merkezde değil            |             14.1 |                    14.1 |                0.666 |                  0.3 |               25.6 |          28.6 |        21.9 |           51 |
| Uzak, çevrede cilt (lezyon 0,6×) |             22.6 |                    20.1 |                0.602 |                  0.6 |               42.2 |          19.6 |        16.4 |           43 |
| Uzak, arkada kumaş (0,6×)        |             46.7 |                    33   |                0.379 |                 10.2 |               42.2 |          23.6 |        31.2 |          141 |
| Çok uzak, arkada kumaş (0,4×)    |             66.7 |                    47.3 |                0.184 |                 24.8 |               28.9 |          18   |        29.8 |          241 |

Riskli lezyon sayısı 343. Değişimler bozulmamış fotoğrafa göre. Sıcaklık T = 0.7627 (model_config.json). Öncelik kuralı yalnızca 'yönlendirme değişti', 'öncelikli' ve 'sınırda' sütunlarını etkiler.
