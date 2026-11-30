# Log Perubahan (`perubahan.md`)

Dokumen ini mencatat seluruh perbaikan struktural, *bug fix*, perapihan kode, serta penambahan analisis & visualisasi pada [EDA1_Hotel_Booking_Dataset.ipynb](file:///home/ridho-the-engineer/Documents/Neural-Network/Hotel-Prediction/eda/EDA1_Hotel_Booking_Dataset.ipynb) berdasarkan rencana di [Problem-Definition.md](file:///home/ridho-the-engineer/Documents/Neural-Network/Hotel-Prediction/Problem-Definition.md) dan [workflow.md](file:///home/ridho-the-engineer/Documents/Neural-Network/Hotel-Prediction/workflow.md).

---

## 1. Perbaikan Alur Eksekusi & Bug State Data (Kritis)

| Masalah Sebelumnya | Perubahan yang Dilakukan | Dampak Teknis |
| :--- | :--- | :--- |
| **State Contamination (`dataset_df` vs `cleaned_df`):** Cell 5 memutasi `dataset_df` *in-place*, Cell 6 membuat `cleaned_df` (tidak pernah dipakai), sementara Cell 7–29 tetap menggunakan `dataset_df` yang masih berisi *missing values* dan anomali `adr`. | Memisahkan secara ketat **`raw_df`** (read-only untuk Audit & Q7) dan **`cleaned_df`** (hasil fungsi `clean_hotel_bookings(raw_df)` untuk seluruh Phase 3 EDA via salinan kerja `eda_df`). | Seluruh statistik & grafik kini konsisten memakai data bersih tanpa memutasi data mentah. |
| **Urutan 6-Point Data Quality Audit Terbalik:** Audit berada di Cell 29 (paling akhir), sehingga Audit #1 (*leakage*) kosong karena kolomnya sudah dihapus di Cell 5. | Memindahkan **6-Point Data Quality Audit** ke **Phase 1 (Cell 4–5)** pada `raw_df` *sebelum* cleaning dijalankan. | Seluruh temuan *leakage*, *null*, duplikat, anomali, kardinalitas, dan *skewness* terekam utuh dan dapat diaudit. |
| **Path CSV Tidak Portabel:** `pd.read_csv('hotel_bookings.csv')` gagal jika notebook dijalankan dari folder `eda/`. | Menggunakan deteksi path otomatis `Path('../hotel_bookings.csv')` vs `Path('hotel_bookings.csv')`. | Notebook dapat dijalankan mulus baik di lokal (`eda/`) maupun di Google Colab. |
| **Bug Visualisasi Skala Sumbu X (Cell 15 Plot B):** `lead_time` (`0–737`) dan `log_lead_time` (`0–6.6`) digabung pada satu sumbu X yang sama sehingga kurva log terhimpit di ujung kiri. | Memisahkannya menjadi 2 subplot berdampingan (`Q3b` untuk `Raw lead_time` dan `Q3c` untuk `log1p(lead_time)`). | Perbandingan bentuk kurva logistik sebelum & sesudah transformasi log kini terbaca akurat. |
| **Bug Render Markdown (Cell 26):** Teks dibungkus literal ```` ```markdown ... ``` ```` sehingga tampil sebagai blok kode mentah. | Dihapus bersama duplikasi Cell 26–27 dan dirapikan menjadi Markdown native pada Cell 25. | Dokumentasi tampil rapi dan mudah dibaca. |

---

## 2. Perapihan Kode (*Code Hygiene* & Penghapusan Redundansi)

1. **Konsolidasi Import ke 1 Sel Tunggal (Cell 1):**
   - Menghapus pernyataan `import` berulang (`pandas`, `numpy`, `matplotlib.pyplot`, `seaborn`) dari **8 sel terpisah** (sebelumnya Cell 13, 15, 17, 19, 21, 25, 27, 29).
   - Memusatkan seluruh import (`Path`, `warnings`, `numpy`, `pandas`, `matplotlib.pyplot`, `seaborn`, `scipy.stats`, `IPython.display.display`) beserta konfigurasi visual global di **Cell 1**.
2. **Penghapusan Sel Kosong & Ad-Hoc:**
   - Menghapus **4 sel kosong** (Cell 2, 23, 30, 31).
   - Menghapus sel cetak ad-hoc yang berserakan (Cell 7 `columns`, Cell 8 `isna().sum()`, Cell 9 `print(dataset_df['is_canceled'])`) karena sudah tercakup di Overview & Audit.
3. **Penghapusan Duplikasi Logika & Analisis:**
   - Menggabungkan Cell 5 dan Cell 6 yang sebelumnya melakukan `drop_duplicates()` dan *drop leakage* dua kali menjadi 1 fungsi deterministik `clean_hotel_bookings()` (Cell 11) + tabel perbandingan *Before vs After Cleaning*.
   - Menghapus duplikasi penuh antara Cell 24–25 dan Cell 26–27 (*Pricing & Stay Structure*) menjadi 1 seksi Q8 yang bersih (Cell 25–26).
   - Menghapus *dead code* definisi variabel `labels` ganda pada Cell 15 (binning `lead_time`).

---

## 3. Penambahan Analisis & Visualisasi yang Belum Ada (Sesuai `Problem-Definition.md`)

| Item `Problem-Definition.md` | Sebelumnya | Penambahan Baru di Notebook |
| :--- | :--- | :--- |
| **Grup G (Missingness & Top-20 Pareto)** | Belum ada | **Cell 6–7:** *Missingness % Bar Chart* + *Top-20 Pareto Chart* (dengan garis kumulatif 80% & 90%) untuk `country` dan `agent` pada `raw_df` guna menentukan cutoff *Top-K*. |
| **Q7 (`assigned_room_type` Leakage Proof)** | Hanya markdown, Cell 23 kosong | **Cell 8–9:** Pembuktian kuantitatif & barplot perbandingan *cancellation rate* antara `Same Room` vs `Reassigned Room` pada `raw_df` sebagai bukti empiris keputusan *drop* (Opsi A). |
| **Q1 & Grup A (Target Balance by Hotel)** | Hanya angka overall tanpa grafik | **Cell 12–13:** Analisis overall + per tipe hotel (`City Hotel` vs `Resort Hotel`) beserta *Grouped Bar Chart* beranotasi jumlah dan persentase. |
| **Q2 & Grup D (Seasonal YoY & Dual-Axis)** | Hanya timeline `year_month` terpisah | **Cell 14–15:** *Dual-Axis Timeline* (Volume Bar + Cancellation Rate Line), tabel ringkasan *Year-over-Year* (2015–2017), dan plot musiman Jan–Dec per tahun untuk mendeteksi *concept drift*. |
| **Grup B (Numerical Distributions & ANN Scaling Diagnostics)** | Belum ada | **Cell 18:** Tabel *skewness*, kuantil (`p50/p95/p99/max`), rekomendasi transformasi ANN, serta grid *Histogram+KDE & Boxplot* split by `is_canceled` untuk `lead_time`, `adr`, `days_in_waiting_list`, `total_stay`. |
| **Grup C (Dual-Panel Risk Profiles & 2D Heatmaps)** | Baru barplot 1 interaksi | **Cell 20–21:** 5 grafik *Dual-Panel* (Volume + Cancellation Rate) untuk `deposit_type`, `market_segment`, `distribution_channel`, `customer_type`, `meal` + **2D Annotated Heatmaps** (Rate % & `n`) untuk `market_segment × deposit_type` dan `hotel × customer_type`. |
| **Q5, Q6 & Grup E (Commitment & Loyalty)** | Belum ada `days_in_waiting_list`, `is_repeated_guest` plot, dan label volume | **Cell 22–24:** Menambahkan `days_in_waiting_list` (`waitlist_flag`), `is_repeated_guest` barplot, *95% CI error bars*, pengelompokan ekor jarang (`4+`), serta label volume `n` di setiap bar. |
| **Q8 (Zero-ADR/Stay Audit & Hotel Comparison)** | Belum ada audit `adr == 0` / `total_stay == 0` & perbandingan hotel | **Cell 25–26:** Audit silang `adr == 0` & `total_stay == 0` terhadap `market_segment` (`Complementary`), serta boxplot perbandingan `adr` dan status pembatalan antar `City Hotel` vs `Resort Hotel`. |
| **Grup F (Multicollinearity & Cramér's V)** | Belum ada | **Cell 27–28:** *Spearman Correlation Heatmap* (25 fitur numerik + daftar pasangan $|r| \ge 0.70$) dan *Bias-Corrected Cramér's V Matrix* (fitur kategorikal). |
| **Phase 4 (Status & Daftar Hal yang Belum Dilaksanakan)** | Belum ada | **Cell 29:** Tabel checklist kelengkapan terhadap `Problem-Definition.md` + daftar eksplisit langkah *post-split* yang sengaja ditunda ke tahap berikutnya (`analysis.md`, Data Splitting, Fit-on-Train Preprocessing/Scaling/Encoding, Baseline & ANN Training di `train/train1.ipynb`). |

---

## 4. Ringkasan Struktur Sel (Sebelum vs. Sesudah)

- **Sebelum:** 32 sel (termasuk 4 sel kosong, 8 sel dengan import berulang, 2 blok duplikat penuh, dan audit di akhir notebook).
- **Sesudah:** **30 sel** (14 Markdown + 16 Code), **0 sel kosong**, **1 sel import tunggal (Cell 1)**, alur eksekusi linear tanpa *leakage* maupun kontaminasi variabel.
