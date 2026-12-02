"""Dayanıklılık testi, 3. adım: Grad-CAM uzak çekimde arka plana mı bakıyor?

Uzaklaştırılmış (arkada kumaş) fotoğraflarda cilt alanının yeri bilindiği için, ısı haritasının ne kadarının kumaşa düştüğü
ve en sıcak noktanın kumaşta olup olmadığı ölçülür. Sitedeki Grad-CAM (gradcam.gradcam_flip, klinik model) kullanılır.

Kullanım: python3 analysis/tugalp/robustness/cam_background.py [--n 60] [--pad-dir ...] [--model-dir models]
Çıktı: analysis/tugalp/tablolar/robustness/gradcam_arka_plan.md ve gradcam_uzak_ornek.jpg (PAD-UFES-20, CC BY 4.0)
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import common as C  # noqa: E402
from perturb import pad_test_keys, zoom_out, SEED  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60, help="her 7. fotoğraftan n tane")
    ap.add_argument("--pad-dir", default=C.DEFAULT_PAD_DIR)
    ap.add_argument("--model-dir", default=C.DEFAULT_MODEL_DIR)
    a = ap.parse_args()
    from gradcam import gradcam_flip, overlay, preprocess
    ens = C.Ensemble(a.model_dir, "hasta", "clin")
    name = ens.cfg.get("gradcam", {}).get("clin", ens.runs[0])
    m, net = ens.cfg["models"][name], ens.nets[name]
    keys = pad_test_keys(a.pad_dir).img_key.tolist()[::7][:a.n]
    rows, tiles = [], []
    for s in (0.6, 0.4):
        rng = np.random.default_rng(SEED)
        for i, k in enumerate(keys):
            im = Image.open(os.path.join(a.pad_dir, "pad_test", f"{k}.jpg")).convert("RGB")
            z = zoom_out(im, s, "fabric", rng)
            w, h = im.size
            sw, sh = int(w * s), int(h * s)
            mk = Image.new("RGB", (w, h))
            ImageDraw.Draw(mk).ellipse(((w - sw) // 2, (h - sh) // 2, (w - sw) // 2 + sw, (h - sh) // 2 + sh), fill=(255, 255, 255))
            x, crop = preprocess(z, m["img_size"], m["mean"], m["std"])
            _, mcrop = preprocess(mk, m["img_size"], m["mean"], m["std"])
            cam, _ = gradcam_flip(net, x)
            camr = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize(crop.size, Image.BILINEAR), float) / 255
            skin = np.asarray(mcrop.convert("L")) > 127
            pk = np.unravel_index(camr.argmax(), camr.shape)
            rows.append({"ölçek": s, "kumaşın alan payı %": 100 * (1 - skin.mean()),
                         "ısının kumaştaki payı %": 100 * camr[~skin].sum() / max(camr.sum(), 1e-9),
                         "en sıcak nokta kumaşta %": 100 * float(not skin[pk])})
            if s == 0.6 and i < 6:
                tiles.append(overlay(crop, cam).resize((220, 220)))
    df = pd.DataFrame(rows).groupby("ölçek", as_index=False).mean().round(1)
    df.insert(1, "fotoğraf", len(keys))
    out = os.path.join(C.RESULTS, "robustness")
    C.md_table(df, os.path.join(out, "gradcam_arka_plan.md"), "Uzak çekimde Grad-CAM'in kumaşa düşen payı",
               f"Model: {name}, sitedeki gradcam_flip (aynalı ortalama). Isı kumaşın alan payından belirgin düşükse model "
               "çoğunlukla lezyona bakıyor demektir; en sıcak noktanın kumaşta olması ise kullanıcının gördüğü hatadır.")
    c = Image.new("RGB", (220 * len(tiles), 220))
    for i, t in enumerate(tiles):
        c.paste(t, (220 * i, 0))
    c.save(os.path.join(out, "gradcam_uzak_ornek.jpg"), quality=85)


if __name__ == "__main__":
    main()
