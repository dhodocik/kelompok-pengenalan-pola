"""Modul Praproses & Ekstraksi Fitur Warna (RGB + HSV, 32 bin = 192 fitur)."""
import io
import numpy as np
from PIL import Image

UKURAN_CITRA = (128, 128)
JUMLAH_BIN = 32


def muat_citra_standar(sumber) -> Image.Image:
    """Memuat citra dari path, bytes, atau PIL.Image menjadi RGB 128x128 (BILINEAR)."""
    if isinstance(sumber, Image.Image):
        img = sumber
    elif isinstance(sumber, (bytes, bytearray)):
        img = Image.open(io.BytesIO(sumber))
    else:
        img = Image.open(sumber)

    return img.convert("RGB").resize(UKURAN_CITRA, resample=Image.Resampling.BILINEAR)


def hitung_kecerahan_rerata(sumber) -> float:
    """Menghitung rata-rata kanal Value (V) HSV untuk pemantauan drift pencahayaan."""
    img_hsv = muat_citra_standar(sumber).convert("HSV")
    arr_hsv = np.asarray(img_hsv, dtype=np.float64)
    return float(np.mean(arr_hsv[:, :, 2]))


def citra_ke_fitur(sumber, mode: str = "RGB+HSV") -> np.ndarray:
    """
    Mengekstrak vektor fitur histogram warna ternormalisasi:
    - mode='RGB+HSV' -> (1, 192) fitur (utama sesuai proposal)
    - mode='RGB'     -> (1, 96) fitur (baseline ablasi)
    - mode='HSV'     -> (1, 96) fitur (studi ablasi)
    """
    img_rgb = muat_citra_standar(sumber)
    arr_rgb = np.asarray(img_rgb, dtype=np.float64)

    img_hsv = img_rgb.convert("HSV")
    arr_hsv = np.asarray(img_hsv, dtype=np.float64)

    fitur_hist = []

    if "RGB" in mode:
        for kanal in range(3):
            hist, _ = np.histogram(arr_rgb[:, :, kanal], bins=JUMLAH_BIN, range=(0, 256))
            hist = hist.astype(np.float64)
            total = hist.sum()
            if total > 0:
                hist /= total
            fitur_hist.append(hist)

    if "HSV" in mode:
        for kanal in range(3):
            hist, _ = np.histogram(arr_hsv[:, :, kanal], bins=JUMLAH_BIN, range=(0, 256))
            hist = hist.astype(np.float64)
            total = hist.sum()
            if total > 0:
                hist /= total
            fitur_hist.append(hist)

    return np.concatenate(fitur_hist).reshape(1, -1)