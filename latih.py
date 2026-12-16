"""Melatih model Color Histogram-KNN sesuai proposal (70/15/15, StandardScaler, GridSearchCV, Ablasi)."""
import json
import platform
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from praproses import JUMLAH_BIN, UKURAN_CITRA, citra_ke_fitur, hitung_kecerahan_rerata

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "model"
MODEL_DIR.mkdir(exist_ok=True)


def jalankan_pelatihan(callback_status=None):
    def lapor(teks):
        print(teks)
        if callback_status:
            callback_status(teks)

    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Folder dataset tidak ditemukan di: {DATA_DIR}")

    kelas_nama = sorted([d.name for d in DATA_DIR.iterdir() if d.is_dir()])
    if len(kelas_nama) < 2:
        raise ValueError("Minimal harus ada 2 folder kelas di dalam 'dataset/' (misal: busuk, kurang segar, segar).")

    lapor(f"Membaca dataset dari {len(kelas_nama)} kelas: {kelas_nama} ...")

    X_rgb_hsv, X_rgb, X_hsv = [], [], []
    y_list, kecerahan_list, path_list = [], [], []
    ekstensi_valid = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

    for idx_kelas, nama_kelas in enumerate(kelas_nama):
        folder_kelas = DATA_DIR / nama_kelas
        for img_path in sorted(folder_kelas.iterdir()):
            if img_path.is_file() and img_path.suffix.lower() in ekstensi_valid:
                try:
                    f_full = citra_ke_fitur(img_path, mode="RGB+HSV")[0]
                    X_rgb_hsv.append(f_full)
                    X_rgb.append(f_full[:96])
                    X_hsv.append(f_full[96:])
                    y_list.append(idx_kelas)
                    kecerahan_list.append(hitung_kecerahan_rerata(img_path))
                    path_list.append(str(img_path))
                except Exception as e:
                    lapor(f"Melewati berkas rusak {img_path.name}: {e}")

    X = np.array(X_rgb_hsv, dtype=np.float64)
    X_only_rgb = np.array(X_rgb, dtype=np.float64)
    X_only_hsv = np.array(X_hsv, dtype=np.float64)
    y = np.array(y_list, dtype=np.int64)
    kecerahan = np.array(kecerahan_list, dtype=np.float64)
    paths = np.array(path_list)

    lapor(f"Total citra valid terbaca: {len(y)} gambar.")

    # Pembagian 70% Latih, 15% Validasi, 15% Uji secara stratified (seed=42)
    idx_semua = np.arange(len(y))
    idx_latih, idx_temp, y_latih, y_temp = train_test_split(
        idx_semua, y, test_size=0.30, stratify=y, random_state=42
    )
    idx_val, idx_uji, y_val, y_uji = train_test_split(
        idx_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
    )

    X_latih, X_val, X_uji = X[idx_latih], X[idx_val], X[idx_uji]
    kec_latih = kecerahan[idx_latih]
    path_uji = paths[idx_uji]

    lapor(f"Split data -> Latih: {len(idx_latih)} | Validasi: {len(idx_val)} | Uji: {len(idx_uji)}")

    # Grid Search + Validasi Silang untuk StandardScaler + KNeighborsClassifier
    lapor("Mencari parameter KNN terbaik (GridSearchCV)...")
    pipa = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier()),
    ])
    param_grid = {
        "knn__n_neighbors": [3, 5, 7, 9],
        "knn__metric": ["euclidean", "manhattan"],
        "knn__weights": ["uniform", "distance"],
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid = GridSearchCV(pipa, param_grid, cv=cv, scoring="f1_macro", n_jobs=-1)
    grid.fit(X_latih, y_latih)

    model_terbaik = grid.best_estimator_
    lapor(f"Parameter terbaik: {grid.best_params_}")

    # Evaluasi pada data validasi dan data uji
    pred_val = model_terbaik.predict(X_val)
    pred_uji = model_terbaik.predict(X_uji)

    akurasi_val = float(accuracy_score(y_val, pred_val))
    akurasi_uji = float(accuracy_score(y_uji, pred_uji))

    # Baseline kelas mayoritas & Studi Ablasi (RGB saja vs HSV saja vs RGB+HSV)
    kelas_mayoritas = int(np.bincount(y_latih).argmax())
    akurasi_mayoritas = float(np.mean(y_uji == kelas_mayoritas))

    model_rgb = Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier(**{k.replace("knn__", ""): v for k, v in grid.best_params_.items()}))])
    model_rgb.fit(X_only_rgb[idx_latih], y_latih)
    akurasi_rgb = float(accuracy_score(y_uji, model_rgb.predict(X_only_rgb[idx_uji])))

    model_hsv = Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier(**{k.replace("knn__", ""): v for k, v in grid.best_params_.items()}))])
    model_hsv.fit(X_only_hsv[idx_latih], y_latih)
    akurasi_hsv = float(accuracy_score(y_uji, model_hsv.predict(X_only_hsv[idx_uji])))

    lapor("\n=== HASIL EVALUASI DATA UJI (15%) ===")
    lapor(f"Baseline Kelas Mayoritas : {akurasi_mayoritas * 100:.2f}%")
    lapor(f"Ablasi RGB Saja (96)     : {akurasi_rgb * 100:.2f}%")
    lapor(f"Ablasi HSV Saja (96)     : {akurasi_hsv * 100:.2f}%")
    lapor(f"Model Utama RGB+HSV (192): {akurasi_uji * 100:.2f}% (Validasi: {akurasi_val * 100:.2f}%)")
    lapor("\nLaporan Klasifikasi per Kelas:\n" + classification_report(y_uji, pred_uji, target_names=kelas_nama, digits=4))
    lapor("Confusion Matrix:\n" + str(confusion_matrix(y_uji, pred_uji)))

    # Simpan artefak model dan metadata
    joblib.dump(model_terbaik, MODEL_DIR / "model_pangan_knn.joblib")
    np.save(MODEL_DIR / "X_uji.npy", X_uji)
    np.save(MODEL_DIR / "y_uji.npy", y_uji)
    (MODEL_DIR / "path_uji.json").write_text(json.dumps(path_uji.tolist(), indent=2), encoding="utf-8")

    metadata = {
        "dibuat": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
        "kelas": kelas_nama,
        "ukuran_citra": list(UKURAN_CITRA),
        "jumlah_bin": JUMLAH_BIN,
        "jumlah_fitur": int(X.shape[1]),
        "parameter_terbaik": grid.best_params_,
        "akurasi_validasi": round(akurasi_val, 4),
        "akurasi_uji": round(akurasi_uji, 4),
        "ablasi": {
            "baseline_mayoritas": round(akurasi_mayoritas, 4),
            "rgb_saja": round(akurasi_rgb, 4),
            "hsv_saja": round(akurasi_hsv, 4),
            "rgb_hsv": round(akurasi_uji, 4),
        },
        "kecerahan_rerata": round(float(np.mean(kec_latih)), 4),
        "kecerahan_std": round(float(np.std(kec_latih)), 4),
    }
    (MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    lapor("\nModel dan metadata berhasil disimpan ke folder 'model/'!")
    return metadata


if __name__ == "__main__":
    jalankan_pelatihan()