"""Memantau pergeseran pencahayaan (kanal Value) per jendela 30 permintaan dari log."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

DIR = Path(__file__).resolve().parent
meta = json.loads((DIR / "model" / "metadata.json").read_text())
log = pd.read_csv(DIR / "log_prediksi_pangan.csv", names=["waktu", "kelas", "latensi_ms", "kecerahan"])

JENDELA = 30
for awal in range(0, len(log), JENDELA):
    w = log.iloc[awal: awal + JENDELA]
    z = (w.kecerahan.mean() - meta["kecerahan_rerata"]) / (
        meta["kecerahan_std"] / np.sqrt(len(w))
    )
    status = "PERINGATAN: drift pencahayaan terdeteksi" if abs(z) > 3 else "normal"
    print(f"permintaan {awal:3d}-{awal + len(w) - 1:3d}: kecerahan={w.kecerahan.mean():6.2f} "
          f"z={z:+6.1f} p95 latensi={w.latensi_ms.quantile(0.95):5.2f} ms -> {status}")
