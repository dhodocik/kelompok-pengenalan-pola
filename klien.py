"""Menguji layanan dengan permintaan normal dan simulasi perubahan pencahayaan (drift)."""
import base64
import io
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from PIL import Image, ImageEnhance
from layanan import LOG, PenanganPangan, ThreadingHTTPServer

DIR = Path(__file__).resolve().parent
path_uji = json.loads((DIR / "model" / "path_uji.json").read_text())
URL = "http://127.0.0.1:8001"

server = ThreadingHTTPServer(("127.0.0.1", 8001), PenanganPangan)
threading.Thread(target=server.serve_forever, daemon=True).start()

def kirim_citra(pil_img):
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    req = urllib.request.Request(
        URL + "/prediksi",
        data=json.dumps({"citra_base64": b64}).encode(),
        headers={"Content-Type": "application/json"}
    )
    try:
        return json.loads(urllib.request.urlopen(req).read())
    except urllib.error.HTTPError as e:
        return {"kode": e.code, **json.loads(e.read())}

print("Cek kesehatan:", json.loads(urllib.request.urlopen(URL + "/kesehatan").read()))

LOG.unlink(missing_ok=True)
for i in range(60):
    img = Image.open(path_uji[i % len(path_uji)])
    kirim_citra(img)

for i in range(60):
    img = Image.open(path_uji[i % len(path_uji)])
    img_gelap = ImageEnhance.Brightness(img).enhance(0.5)
    kirim_citra(img_gelap)

print("Selesai mengirim 120 permintaan (60 normal + 60 kondisi gelap).")
server.shutdown()
