# Uzak çekimde Grad-CAM'in kumaşa düşen payı

|   ölçek |   fotoğraf |   kumaşın alan payı % |   ısının kumaştaki payı % |   en sıcak nokta kumaşta % |
|--------:|-----------:|----------------------:|--------------------------:|---------------------------:|
|     0.4 |         60 |                  83.3 |                      46.9 |                          0 |
|     0.6 |         60 |                  62.5 |                      19.5 |                          0 |

Model: clin_efficientnet_b3_pad, sitedeki gradcam_flip (aynalı ortalama). Isı kumaşın alan payından belirgin düşükse model çoğunlukla lezyona bakıyor demektir; en sıcak noktanın kumaşta olması ise kullanıcının gördüğü hatadır.
