"""Dayanıklılık testi, 1. adım: aynı lezyon, farklı çekim koşulu (rapor Bölüm 6.5, Tablo 15).

PAD-UFES-20'nin eğitimde hiç kullanılmayan 433 test fotoğrafı kontrollü biçimde bozulur (uzaklaştırma, kumaş arka plan,
ışık, merkez dışı, JPEG) ve sitedeki hasta modundan (iki klinik model + sıcaklık ölçekleme) geçirilir. Ham olasılıklar
lezyon bazlı olduğu için repoya değil çalışma klasörüne yazılır; tabloyu analyze.py üretir.

Kullanım (repo kökünden):
  python3 analysis/tugalp/robustness/perturb.py --all                 # tek görünüm, tüm koşullar (~25 dk, CPU)
  python3 analysis/tugalp/robustness/perturb.py --tta --n 250 orig zoom60_fabric zoom40_fabric warm
                                                                        # üç ölçekli kırpma ortalaması (denenip benimsenmedi)
Seçenekler: --pad-dir ~/Downloads/sonuclar/pad  --model-dir models  --work ~/Downloads/sonuclar/robustness
"""
import argparse
import io
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as C  # noqa: E402

SEED = 42


def fabric(w, h, rng):
    """Kumaşa benzeyen dokulu arka plan (mavi, beyaz, koyu gri ya da kahverengi)."""
    base = np.array([[52, 84, 150], [225, 225, 220], [70, 70, 75], [150, 120, 95]][rng.integers(4)], float)
    noise = rng.normal(0, 18, (h // 4 + 1, w // 4 + 1, 1)) + rng.normal(0, 6, (h // 4 + 1, w // 4 + 1, 3))
    tex = np.clip(base + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(tex).resize((w, h), Image.BILINEAR).filter(ImageFilter.GaussianBlur(1))


def zoom_out(im, s, bg, rng):
    """Fotoğrafı s katına küçültüp aynı boyuttaki karenin ortasına koyar: lezyon karede küçük görünür.
    bg="reflect": çevre aynalanmış cilt (sadece ölçek etkisi); bg="fabric": yumuşak kenarlı cilt alanı + kumaş."""
    w, h = im.size
    small = im.resize((int(w * s), int(h * s)), Image.BILINEAR)
    if bg == "reflect":
        a = np.asarray(small)
        ph, pw = h - small.height, w - small.width
        a = np.pad(a, ((ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2), (0, 0)), mode="reflect")
        return Image.fromarray(a)
    canvas = fabric(w, h, rng)
    mask = Image.new("L", small.size, 0)
    ImageDraw.Draw(mask).ellipse((0, 0, small.width, small.height), fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(small.width * 0.06))
    canvas.paste(small, ((w - small.width) // 2, (h - small.height) // 2), mask)
    return canvas


def shift(im, f=0.75, dx=0.25, dy=0.25):
    """Kenarın %75'i kadar kare, sol üste kaydırılmış: lezyon merkezde değil."""
    w, h = im.size
    cw = int(min(w, h) * f)
    x0, y0 = int((w - cw) * dx), int((h - cw) * dy)
    return im.crop((x0, y0, x0 + cw, y0 + cw))


def jpeg(im, q):
    b = io.BytesIO()
    im.save(b, format="JPEG", quality=q)
    return Image.open(io.BytesIO(b.getvalue())).convert("RGB")


def tint(im, rgb):
    a = np.asarray(im).astype(float) * np.array(rgb)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


COND = {
    "orig": lambda im, r: im,
    "jpeg60": lambda im, r: jpeg(im, 60),
    "dark": lambda im, r: ImageEnhance.Brightness(im).enhance(0.7),
    "bright": lambda im, r: ImageEnhance.Brightness(im).enhance(1.3),
    "warm": lambda im, r: tint(im, (1.12, 1.0, 0.82)),
    "cool": lambda im, r: tint(im, (0.88, 1.0, 1.15)),
    "shift": lambda im, r: shift(im),
    "zoom60_reflect": lambda im, r: zoom_out(im, 0.6, "reflect", r),
    "zoom40_reflect": lambda im, r: zoom_out(im, 0.4, "reflect", r),
    "zoom60_fabric": lambda im, r: zoom_out(im, 0.6, "fabric", r),
    "zoom40_fabric": lambda im, r: zoom_out(im, 0.4, "fabric", r),
}
REPORTED = ["orig", "jpeg60", "dark", "warm", "shift", "zoom60_reflect", "zoom60_fabric", "zoom40_fabric"]


def views(im, scales=(1.0, 0.75, 0.5)):
    """Çok ölçekli merkez kırpma: tam görüntü + ortadan %75 + ortadan %50 (kare)."""
    w, h = im.size
    s = min(w, h)
    out = []
    for f in scales:
        c = int(s * f)
        out.append(im.crop(((w - c) // 2, (h - c) // 2, (w - c) // 2 + c, (h - c) // 2 + c)))
    return out


def pad_test_keys(pad_dir):
    """PAD test fotoğraflarının adı ve MILK10k sınıf etiketi (Kaggle'ın kaydettiği tahmin dosyasından)."""
    f = [x for x in os.listdir(pad_dir) if x.startswith("preds_") and x.endswith(".csv")][0]
    p = pd.read_csv(os.path.join(pad_dir, f))
    return p[p.fold == "pad_test"][["img_key", "label"]].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("conds", nargs="*")
    ap.add_argument("--all", action="store_true", help="rapordaki 8 koşulun hepsi")
    ap.add_argument("--tta", action="store_true", help="üç ölçekli merkez kırpma ortalaması")
    ap.add_argument("--n", type=int, default=None, help="yalnızca ilk n fotoğraf (TTA için 250 kullanıldı)")
    ap.add_argument("--pad-dir", default=C.DEFAULT_PAD_DIR)
    ap.add_argument("--model-dir", default=C.DEFAULT_MODEL_DIR)
    ap.add_argument("--work", default=os.path.join(C.SONUC, "robustness"))
    a = ap.parse_args()
    conds = REPORTED if a.all else a.conds
    assert conds and all(c in COND for c in conds), f"koşullar: {list(COND)}"
    os.makedirs(a.work, exist_ok=True)
    keys = pad_test_keys(a.pad_dir)
    keys.to_csv(os.path.join(a.work, "pad_test_keys.csv"), index=False)
    ks = keys.img_key.tolist()[:a.n] if a.n else keys.img_key.tolist()
    ens = C.Ensemble(a.model_dir, "hasta", "clin")
    for c in conds:
        fn = os.path.join(a.work, f"{'tta' if a.tta else 'raw'}_{c}.npy")
        if os.path.exists(fn):
            print("var, atlandı:", fn)
            continue
        rng = np.random.default_rng(SEED)
        P = []
        for i in range(0, len(ks), 8):
            ims = [COND[c](Image.open(os.path.join(a.pad_dir, "pad_test", f"{k}.jpg")).convert("RGB"), rng) for k in ks[i:i + 8]]
            if a.tta:
                flat = [x for im in ims for x in views(im)]
                P.append(ens.raw(flat).reshape(len(ims), 3, -1).mean(1))
            else:
                P.append(ens.raw(ims))
        np.save(fn, np.vstack(P))
        print("bitti:", c, flush=True)


if __name__ == "__main__":
    main()
