"""Layanan HTTP inferensi kesegaran pangan menggunakan pustaka standar Python."""
import base64
import csv
import io
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import joblib
from PIL import Image, UnidentifiedImageError
from praproses import citra_ke_fitur, hitung_kecerahan_rerata

DIR = Path(__file__).resolve().parent
META = json.loads((DIR / "model" / "metadata.json").read_text())
KELAS_NAMA = META["kelas"]
MODEL = joblib.load(DIR / "model" / "model_pangan_knn.joblib")
LOG = DIR / "log_prediksi_pangan.csv"
MAKS_BYTE = 5 * 1024 * 1024  # batas maksimal 5 MB per permintaan
KUNCI_LOG = threading.Lock()

class PenanganPangan(BaseHTTPRequestHandler):
    timeout = 10

    def _kirim(self, kode, isi):
        data = json.dumps(isi).encode()
        self.send_response(kode)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/kesehatan":
            self._kirim(200, {"status": "ok", "model": "ColorHistogram-KNN", "kelas": KELAS_NAMA})
        else:
            self._kirim(404, {"galat": "alamat tidak ditemukan"})

    def do_POST(self):
        if self.path != "/prediksi":
            return self._kirim(404, {"galat": "alamat tidak ditemukan"})
        try:
            panjang = int(self.headers.get("Content-Length", 0))
            if not 0 < panjang <= MAKS_BYTE:
                return self._kirim(413, {"galat": f"ukuran isi harus 1-{MAKS_BYTE} byte"})
            payload = json.loads(self.rfile.read(panjang))
            img_bytes = base64.b64decode(payload["citra_base64"], validate=True)
            citra = Image.open(io.BytesIO(img_bytes))
            citra.verify()
            citra = Image.open(io.BytesIO(img_bytes))
        except (KeyError, ValueError, TypeError, UnidentifiedImageError) as e:
            return self._kirim(400, {"galat": f"masukan citra tidak valid: {e}"})

        t0 = time.perf_counter()
        fitur = citra_ke_fitur(citra)
        idx_kelas = int(MODEL.predict(fitur)[0])
        label = KELAS_NAMA[idx_kelas]
        kecerahan = hitung_kecerahan_rerata(citra)
        ms = (time.perf_counter() - t0) * 1000

        with KUNCI_LOG, open(LOG, "a", newline="") as f:
            csv.writer(f).writerow([
                round(time.time(), 3), label, round(ms, 3), round(kecerahan, 3)
            ])
        self._kirim(200, {"kelas": label, "latensi_ms": round(ms, 3)})

    def log_message(self, *args):
        pass

if __name__ == "__main__":
    print("Layanan kesegaran pangan berjalan di port 8001...")
    ThreadingHTTPServer(("0.0.0.0", 8001), PenanganPangan).serve_forever()
