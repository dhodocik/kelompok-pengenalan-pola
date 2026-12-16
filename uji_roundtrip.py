"""Uji jalur ganda (notebook vs aplikasi) dan simulasi skew urutan kanal warna (BGR)."""
import json
from pathlib import Path
import joblib
import numpy as np
from PIL import Image
from praproses import citra_ke_fitur

DIR = Path(__file__).resolve().parent
MODEL = joblib.load(DIR / "model" / "model_pangan_knn.joblib")
X_uji = np.load(DIR / "model" / "X_uji.npy")
y_uji = np.load(DIR / "model" / "y_uji.npy")
path_uji = json.loads((DIR / "model" / "path_uji.json").read_text())

pred_notebook = MODEL.predict(X_uji)
pred_aplikasi = np.array([MODEL.predict(citra_ke_fitur(p))[0] for p in path_uji])

pred_skew_bgr = []
for p in path_uji:
    img_bgr = Image.fromarray(np.asarray(Image.open(p).convert("RGB"))[:, :, ::-1])
    pred_skew_bgr.append(MODEL.predict(citra_ke_fitur(img_bgr))[0])
pred_skew_bgr = np.array(pred_skew_bgr)

print(f"Akurasi jalur notebook (matriks fitur) : {np.mean(pred_notebook == y_uji):.3f}")
print(f"Akurasi jalur aplikasi (berkas citra)  : {np.mean(pred_aplikasi == y_uji):.3f}")
print(f"Konsistensi kedua jalur (round-trip)   : {np.mean(pred_aplikasi == pred_notebook):.3f}")
print(f"Akurasi jika kanal warna tertukar BGR  : {np.mean(pred_skew_bgr == y_uji):.3f}")
