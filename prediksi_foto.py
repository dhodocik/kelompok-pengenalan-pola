"""Mengirim satu berkas foto ke layanan HTTP /prediksi dan mencetak hasilnya."""
import base64
import json
import sys
import urllib.error
import urllib.request

if len(sys.argv) < 2:
    print("Cara pakai: python prediksi_foto.py nama_foto.jpg")
    sys.exit(1)

with open(sys.argv[1], "rb") as f:
    b64 = base64.b64encode(f.read()).decode()

req = urllib.request.Request(
    "http://127.0.0.1:8001/prediksi",
    data=json.dumps({"citra_base64": b64}).encode(),
    headers={"Content-Type": "application/json"},
)

try:
    print(urllib.request.urlopen(req).read().decode())
except urllib.error.URLError as e:
    print("Gagal terhubung ke layanan (pastikan layanan.py sudah berjalan):", e)
