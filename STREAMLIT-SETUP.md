# Panduan Setup & Dependency Streamlit Dashboard (`app.py`)

Dokumen ini menjelaskan prasyarat dependensi Python dan cara menjalankan **Hotel Booking ML Analytics Dashboard** ([app.py](app.py)).

---

## 1. Prasyarat Sistem
- **Python:** `3.10` – `3.12` (terverifikasi pada `Python 3.12.4`).
- **Dataset:** Pastikan file `hotel_bookings.csv` berada di root folder proyek (`Neural-Network/`).
- **Artefak:** Folder `artifacts_streamlit/` sudah berisi snapshot awal (`metrics_summary.json` & `training_history.csv`).

---

## 2. Daftar Dependency (`requirements.txt`)

Seluruh library yang dibutuhkan untuk menjalankan `app.py` tercatat di [requirements.txt](requirements.txt):

| Package | Versi Minimum | Kegunaan di `app.py` |
| :--- | :--- | :--- |
| `streamlit` | `>=1.38.0` | Framework web dashboard interaktif |
| `pandas` | `>=2.2.0` | Pengolahan tabel metrik, riwayat epoch, & agregasi EDA |
| `numpy` | `>=1.26.0` | Operasi array & pembacaan `.npz` prediksi evaluasi |
| `plotly` | `>=5.22.0` | Visualisasi grafik interaktif (ROC, PR, Calibration, Loss, Confusion Matrix) |
| `scikit-learn` | `>=1.5.0` | Perhitungan kurva ROC, Precision-Recall, Calibration, & Confusion Matrix |

> **Catatan:** Anda **tidak perlu** menginstall `torch` atau `lightgbm` di laptop untuk menjalankan dashboard ini, karena pelatihan tetap dilakukan di Google Colab dan hasilnya diekspor sebagai artefak ringan.

### Cara Install Manual
```bash
pip install -r requirements.txt
```

---

## 3. Cara Menjalankan Dashboard

### Opsi A — Menggunakan Script Otomatis (Direkomendasikan)
- **Windows:** Klik dua kali atau jalankan di terminal:
  ```bat
  run_dashboard.bat
  ```
- **Linux / macOS / Git Bash:**
  ```bash
  chmod +x run_dashboard.sh
  ./run_dashboard.sh
  ```

### Opsi B — Perintah Manual
Jika perintah `streamlit` tidak dikenali di PATH Windows, gunakan `python -m streamlit`:
```bash
python -m streamlit run app.py
```
Dashboard akan terbuka di `http://localhost:8501`.

---

## 4. Sinkronisasi Data Lengkap dari Google Colab (Opsional)
Untuk membuka kurva **ROC-AUC**, **Precision-Recall**, **Reliability Diagram**, **Slider Threshold Dinamis**, dan **LightGBM Feature Importance** secara penuh:
1. Buka `train/train4.ipynb` di Google Colab dan jalankan seluruh sel hingga sel terakhir (**Export Bundle untuk Streamlit Dashboard**).
2. Unduh file `streamlit_bundle.zip` yang dihasilkan Colab.
3. Upload langsung `streamlit_bundle.zip` melalui **Sidebar** di dashboard Streamlit (atau ekstrak ke folder `artifacts_streamlit/`).
