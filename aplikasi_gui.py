"""Aplikasi Desktop (GUI) Deteksi Kualitas & Kesegaran Produk Pangan (Upload Foto + Kamera Webcam)."""
import csv
import json
import threading
import time
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import joblib
import numpy as np
from PIL import Image, ImageTk

from latih import jalankan_pelatihan
from praproses import citra_ke_fitur, hitung_kecerahan_rerata

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "model_pangan_knn.joblib"
META_PATH = BASE_DIR / "model" / "metadata.json"
LOG_FILE = BASE_DIR / "log_prediksi_pangan.csv"

AMBANG_Z_DRIFT = 3.0


def muat_model_dan_meta():
    if not MODEL_PATH.exists() or not META_PATH.exists():
        raise FileNotFoundError("Model belum ditemukan! Jalankan 'python latih.py' terlebih dahulu.")
    model = joblib.load(MODEL_PATH)
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    return model, meta


MODEL, META = muat_model_dan_meta()
KELAS_LIST = META["kelas"]


def catat_log(sumber: str, kelas: str, keyakinan: float, latensi_ms: float, kecerahan: float, z_score: float, status_drift: str):
    file_baru = not LOG_FILE.exists()
    with open(LOG_FILE, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if file_baru:
            writer.writerow(["waktu", "sumber", "kelas", "keyakinan_persen", "latensi_ms", "kecerahan_v", "z_score", "status_drift"])
        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            sumber,
            kelas,
            f"{keyakinan:.2f}",
            f"{latensi_ms:.2f}",
            f"{kecerahan:.2f}",
            f"{z_score:.2f}",
            status_drift,
        ])


def jalankan_aplikasi():
    root = tk.Tk()
    root.title("Deteksi Kesegaran Produk Pangan (Color Histogram + KNN)")
    root.geometry("960x640")
    root.minsize(900, 600)

    style = ttk.Style()
    if "vista" in style.theme_names():
        style.theme_use("vista")

    state = {
        "kamera_aktif": False,
        "cap": None,
        "frame_terakhir": None,
        "photo_tampil": None,
        "sedang_training": False,
    }

    # --- HEADER ---
    header = ttk.Frame(root, padding=(14, 10))
    header.pack(fill="x")

    ttk.Label(
        header,
        text="Deteksi Kualitas & Kesegaran Produk Pangan (RGB+HSV Histogram + KNN)",
        font=("Segoe UI", 12, "bold"),
    ).pack(side="left")

    lbl_meta = ttk.Label(
        header,
        text=f"Kelas: {', '.join(KELAS_LIST)} | Akurasi Uji: {META.get('akurasi_uji', 0)*100:.2f}%",
        font=("Segoe UI", 9),
        foreground="#444444",
    )
    lbl_meta.pack(side="right")

    ttk.Separator(root, orient="horizontal").pack(fill="x", padx=14)

    # --- KONTEN UTAMA (2 KOLOM) ---
    kontainer = ttk.Frame(root, padding=14)
    kontainer.pack(fill="both", expand=True)
    kontainer.columnconfigure(0, weight=3)
    kontainer.columnconfigure(1, weight=2)
    kontainer.rowconfigure(0, weight=1)

    # ==================== KOLOM KIRI: INPUT FOTO & KAMERA ====================
    panel_kiri = ttk.LabelFrame(kontainer, text="Input Citra Produk Pangan (Upload / Kamera)", padding=10)
    panel_kiri.grid(row=0, column=0, sticky="nsew", padx=(0, 8))

    bar_tombol = ttk.Frame(panel_kiri)
    bar_tombol.pack(fill="x", pady=(0, 10))

    canvas_img = tk.Label(
        panel_kiri,
        text="Belum ada foto dipilih.\nKlik 'Upload Foto' atau 'Nyalakan Kamera'.",
        bg="#1e1e1e",
        fg="#cccccc",
        font=("Segoe UI", 10),
    )
    canvas_img.pack(fill="both", expand=True)

    # ==================== KOLOM KANAN: HASIL PREDIKSI & PEMANTAUAN ====================
    panel_kanan = ttk.Frame(kontainer)
    panel_kanan.grid(row=0, column=1, sticky="nsew", padx=(8, 0))

    grp_hasil = ttk.LabelFrame(panel_kanan, text="Hasil Klasifikasi Kesegaran", padding=12)
    grp_hasil.pack(fill="x", pady=(0, 10))

    lbl_prediksi = ttk.Label(grp_hasil, text="-", font=("Segoe UI", 22, "bold"), foreground="#1a73e8")
    lbl_prediksi.pack(anchor="w")

    lbl_keyakinan = ttk.Label(grp_hasil, text="Tingkat Keyakinan : -", font=("Segoe UI", 10))
    lbl_keyakinan.pack(anchor="w", pady=(4, 2))

    lbl_prob_detail = ttk.Label(grp_hasil, text="Rincian Probabilitas : -", font=("Segoe UI", 9), foreground="#555555", wraplength=320)
    lbl_prob_detail.pack(anchor="w", pady=(2, 0))

    # --- MONITORING LATENSI & DRIFT PENCAHAYAAN (SESUAI PROPOSAL) ---
    grp_monitor = ttk.LabelFrame(panel_kanan, text="Pemantauan Sistem & Drift Pencahayaan", padding=12)
    grp_monitor.pack(fill="x", pady=(0, 10))

    lbl_latensi = ttk.Label(grp_monitor, text="Latensi Inferensi : - ms (Target < 50 ms)", font=("Segoe UI", 9))
    lbl_latensi.pack(anchor="w", pady=2)

    lbl_cahaya = ttk.Label(grp_monitor, text="Kecerahan (Kanal V) : - (Z-score: -)", font=("Segoe UI", 9))
    lbl_cahaya.pack(anchor="w", pady=2)

    lbl_drift = ttk.Label(grp_monitor, text="Status Pencahayaan : Menunggu input...", font=("Segoe UI", 9, "bold"), foreground="#2e7d32")
    lbl_drift.pack(anchor="w", pady=(4, 0))

    # --- PELATIHAN ULANG (ADAPTASI) ---
    grp_latih = ttk.LabelFrame(panel_kanan, text="Adaptasi / Latih Ulang Model", padding=12)
    grp_latih.pack(fill="both", expand=True)

    lbl_status_latih = ttk.Label(grp_latih, text="Model siap digunakan.", font=("Segoe UI", 9), wraplength=320)
    lbl_status_latih.pack(anchor="w", pady=(0, 8))

    def tampilkan_pil_di_layar(pil_img: Image.Image):
        w_box = max(canvas_img.winfo_width(), 440)
        h_box = max(canvas_img.winfo_height(), 360)
        salinan = pil_img.copy()
        salinan.thumbnail((w_box - 10, h_box - 10), Image.Resampling.LANCZOS)
        tk_img = ImageTk.PhotoImage(salinan)
        state["photo_tampil"] = tk_img
        canvas_img.configure(image=tk_img, text="")

    def proses_prediksi_citra(pil_img: Image.Image, sumber: str, simpan_log: bool = True):
        t0 = time.perf_counter()
        fitur = citra_ke_fitur(pil_img, mode="RGB+HSV")
        idx_pred = int(MODEL.predict(fitur)[0])
        proba = MODEL.predict_proba(fitur)[0]
        latensi_ms = (time.perf_counter() - t0) * 1000.0

        nama_kelas = KELAS_LIST[idx_pred].upper()
        keyakinan = float(proba[idx_pred]) * 100.0

        # Pemantauan covariate shift pencahayaan (kanal Value)
        nilai_v = hitung_kecerahan_rerata(pil_img)
        mean_v_latih = float(META.get("kecerahan_rerata", 128.0))
        std_v_latih = max(float(META.get("kecerahan_std", 30.0)), 1e-5)
        z_score = (nilai_v - mean_v_latih) / std_v_latih

        if abs(z_score) > AMBANG_Z_DRIFT:
            status_drift = "PERINGATAN: Drift pencahayaan terdeteksi!"
            warna_drift = "#c62828"
        else:
            status_drift = "Normal (pencahayaan sesuai data latih)"
            warna_drift = "#2e7d32"

        # Warna teks kelas
        if "SEGAR" in nama_kelas and "KURANG" not in nama_kelas:
            warna_kelas = "#2e7d32"
        elif "KURANG" in nama_kelas:
            warna_kelas = "#ef6c00"
        else:
            warna_kelas = "#c62828"

        lbl_prediksi.configure(text=nama_kelas, foreground=warna_kelas)
        lbl_keyakinan.configure(text=f"Tingkat Keyakinan : {keyakinan:.2f}%")
        rincian = " | ".join([f"{KELAS_LIST[i]}: {proba[i]*100:.1f}%" for i in range(len(KELAS_LIST))])
        lbl_prob_detail.configure(text=f"Probabilitas : {rincian}")

        status_lat = "OK (< 50 ms)" if latensi_ms < 50.0 else "Melebihi 50 ms"
        lbl_latensi.configure(text=f"Latensi Inferensi : {latensi_ms:.2f} ms [{status_lat}]")
        lbl_cahaya.configure(text=f"Kecerahan (Kanal V) : {nilai_v:.1f} (Z-score: {z_score:+.2f})")
        lbl_drift.configure(text=f"Status : {status_drift}", foreground=warna_drift)

        if simpan_log:
            catat_log(sumber, nama_kelas, keyakinan, latensi_ms, nilai_v, z_score, status_drift)

    def hentikan_kamera():
        state["kamera_aktif"] = False
        if state["cap"] is not None:
            state["cap"].release()
            state["cap"] = None
        btn_kamera.configure(text="Nyalakan Kamera")
        btn_jepret.configure(state="disabled")

    def aksi_upload_foto():
        if state["kamera_aktif"]:
            hentikan_kamera()
        path_file = filedialog.askopenfilename(
            title="Pilih Foto Produk Pangan",
            filetypes=[("File Gambar", "*.jpg *.jpeg *.png *.bmp *.webp")],
        )
        if not path_file:
            return
        pil_img = Image.open(path_file).convert("RGB")
        tampilkan_pil_di_layar(pil_img)
        proses_prediksi_citra(pil_img, sumber=f"upload:{Path(path_file).name}", simpan_log=True)

    def loop_kamera():
        if not state["kamera_aktif"] or state["cap"] is None:
            return
        ok, frame_bgr = state["cap"].read()
        if ok:
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(frame_rgb)
            state["frame_terakhir"] = pil_img
            tampilkan_pil_di_layar(pil_img)
            # Prediksi real-time setiap frame tanpa memenuhi file CSV log
            proses_prediksi_citra(pil_img, sumber="kamera_live", simpan_log=False)
        root.after(60, loop_kamera)

    def aksi_toggle_kamera():
        if state["kamera_aktif"]:
            hentikan_kamera()
            return
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            messagebox.showerror("Kamera Tidak Ditemukan", "Pastikan webcam laptop aktif atau tidak sedang dipakai aplikasi lain.")
            return
        state["cap"] = cap
        state["kamera_aktif"] = True
        btn_kamera.configure(text="Matikan Kamera")
        btn_jepret.configure(state="normal")
        loop_kamera()

    def aksi_jepret_dan_catat():
        if state["frame_terakhir"] is not None:
            proses_prediksi_citra(state["frame_terakhir"], sumber="kamera_capture", simpan_log=True)
            messagebox.showinfo("Tersimpan", "Hasil deteksi dari kamera berhasil dicatat ke log!")

    def aksi_latih_ulang():
        if state["sedang_training"]:
            return
        state["sedang_training"] = True
        btn_latih.configure(state="disabled")

        def worker():
            global MODEL, META, KELAS_LIST
            try:
                meta_baru = jalankan_pelatihan(
                    callback_status=lambda msg: root.after(0, lambda: lbl_status_latih.configure(text=msg.strip()[:120]))
                )
                MODEL, META = muat_model_dan_meta()
                KELAS_LIST = META["kelas"]
                root.after(0, lambda: lbl_meta.configure(text=f"Kelas: {', '.join(KELAS_LIST)} | Akurasi Uji: {META.get('akurasi_uji', 0)*100:.2f}%"))
                root.after(0, lambda: lbl_status_latih.configure(text="Pelatihan ulang selesai! Model baru aktif."))
                root.after(0, lambda: messagebox.showinfo("Sukses", f"Model berhasil dilatih ulang!\nAkurasi uji terbaru: {meta_baru['akurasi_uji']*100:.2f}%"))
            except Exception as err:
                root.after(0, lambda: messagebox.showerror("Gagal Latih Ulang", str(err)))
            finally:
                state["sedang_training"] = False
                root.after(0, lambda: btn_latih.configure(state="normal"))

        threading.Thread(target=worker, daemon=True).start()

    btn_upload = ttk.Button(bar_tombol, text="Upload Foto...", command=aksi_upload_foto)
    btn_upload.pack(side="left", padx=(0, 6))

    btn_kamera = ttk.Button(bar_tombol, text="Nyalakan Kamera", command=aksi_toggle_kamera)
    btn_kamera.pack(side="left", padx=(0, 6))

    btn_jepret = ttk.Button(bar_tombol, text="Simpan Log Kamera", command=aksi_jepret_dan_catat, state="disabled")
    btn_jepret.pack(side="left")

    btn_latih = ttk.Button(grp_latih, text="Latih Ulang Model dari Dataset", command=aksi_latih_ulang)
    btn_latih.pack(anchor="w")

    def saat_tutup():
        hentikan_kamera()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", saat_tutup)
    root.mainloop()


if __name__ == "__main__":
    jalankan_aplikasi()