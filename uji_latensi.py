"""Mengukur ukuran model, memori proses (RSS), latensi p50/p95, dan throughput."""
import json
import os
import platform
import sys
import time
import tracemalloc
from pathlib import Path
import joblib
import numpy as np
from praproses import citra_ke_fitur

def rss_puncak():
    try:
        import resource
    except ImportError:
        return "tidak tersedia (Windows)"
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    mb = rss / 1024 / (1024 if sys.platform == "darwin" else 1)
    return f"{mb:.1f} MB"

DIR = Path(__file__).resolve().parent
model_path = DIR / "model" / "model_pangan_knn.joblib"
path_uji = json.loads((DIR / "model" / "path_uji.json").read_text())
X_uji = np.load(DIR / "model" / "X_uji.npy")

print("Platform target :", platform.machine(), "|", platform.platform())
print("RSS sebelum muat:", rss_puncak())

model = joblib.load(model_path)
contoh_path = path_uji[0]

for _ in range(20):
    model.predict(citra_ke_fitur(contoh_path))

tracemalloc.start()
model.predict(X_uji)
alok_kb = tracemalloc.get_traced_memory()[1] / 1024
tracemalloc.stop()

waktu_e2e = []
for _ in range(200):
    t0 = time.perf_counter()
    fitur = citra_ke_fitur(contoh_path)
    _ = model.predict(fitur)
    waktu_e2e.append((time.perf_counter() - t0) * 1000)

t0 = time.perf_counter()
for _ in range(50):
    model.predict(X_uji)
throughput = (50 * len(X_uji)) / (time.perf_counter() - t0)

print(f"Ukuran berkas model : {os.path.getsize(model_path) / 1024:.1f} KB")
print(f"Alokasi Python      : {alok_kb:.1f} KB")
print(f"Latensi end-to-end  : p50 = {np.percentile(waktu_e2e, 50):.2f} ms | p95 = {np.percentile(waktu_e2e, 95):.2f} ms")
print(f"Throughput prediksi : {throughput:.0f} sampel/detik")
print("RSS puncak proses   :", rss_puncak())
