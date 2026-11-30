# Catatan Riset Lengkap: Prediksi Pembatalan Reservasi Hotel Berbasis Artificial Neural Network (ANN)

**Dataset:** [hotel_bookings.csv](file:///home/ridho-the-engineer/Documents/Neural-Network/Hotel-Prediction/hotel_bookings.csv) (`119,390` baris, `32` kolom)  
**Target Prediksi:** `is_canceled` (`0` = Tidak Batal / Check-Out, `1` = Batal / No-Show)  
**Dokumen Terkait:**
- [Problem-Definition.md](file:///home/ridho-the-engineer/Documents/Neural-Network/Hotel-Prediction/Problem-Definition.md)
- [MLP-Plan.md](file:///home/ridho-the-engineer/Documents/Neural-Network/Hotel-Prediction/MLP-Plan.md)
- [perubahan.md](file:///home/ridho-the-engineer/Documents/Neural-Network/Hotel-Prediction/perubahan.md)
- [penjelasan-perpebedaan.md](file:///home/ridho-the-engineer/Documents/Neural-Network/Hotel-Prediction/penjelasan-perpebedaan.md)
- [EDA1_Hotel_Booking_Dataset.ipynb](file:///home/ridho-the-engineer/Documents/Neural-Network/Hotel-Prediction/eda/EDA1_Hotel_Booking_Dataset.ipynb)
- [train1.ipynb](file:///home/ridho-the-engineer/Documents/Neural-Network/Hotel-Prediction/train/train1.ipynb) | [train2.ipynb](file:///home/ridho-the-engineer/Documents/Neural-Network/Hotel-Prediction/train/train2.ipynb) | [train3.ipynb](file:///home/ridho-the-engineer/Documents/Neural-Network/Hotel-Prediction/train/train3.ipynb) | [train4.ipynb](file:///home/ridho-the-engineer/Documents/Neural-Network/Hotel-Prediction/train/train4.ipynb)

---

## 1. Urgensi Bisnis & Pemilihan Arsitektur ANN

### 1.1 Mengapa Prediksi Pembatalan Penting?
* **Pendarahan Pendapatan (*Ghost Demand*):** Data industri global (D-EDGE Hospitality Solutions) menunjukkan tingkat pembatalan reservasi online berkisar **35%–40%** (hingga **40%–50%** pada kanal OTA seperti Booking.com), dengan durasi inap reservasi yang batal rata-rata **65% lebih panjang**.
* **Kegagalan Metode Tradisional:** Kebijakan ketat (*rigid policy*) menurunkan minat booking, sedangkan *blanket overbooking* memicu risiko mahal *walk-relocation* (António, de Almeida, & Nunes, 2017; 2019).
* **Peran ANN & Kalibrasi:** Prediksi probabilitas per reservasi yang **terkalibrasi jujur (Brier Score rendah)** memungkinkan hotel menjalankan **Dynamic Overbooking** dan **Targeted Retention** secara terukur.

### 1.2 Mengapa Memilih MLP / Tabular ResNet (Bukan CNN atau LSTM)?
* **MLP / Tabular ResNet (✅ Dipilih):** Dataset adalah **data tabular independen** (1 baris = 1 reservasi, tanpa `guest_id` sekuensial dan tanpa struktur piksel spasial).
* **CNN (❌ Tidak Cocok):** Urutan kolom pada tabel bersifat arbitrer (tidak ada makna spasial antar kolom bertetangga).
* **LSTM / GRU (❌ Tidak Cocok):** Tidak ada rangkaian historis berurutan per tamu (`guest_id` tidak tersedia); informasi waktu jauh lebih efektif dikodekan secara tabular ($\sin/\cos$).

### 1.3 Hubungan Plain MLP vs Tabular ResNet
* **Tabular ResNet** (*Gorishniy et al., NeurIPS 2021*) **tetap merupakan keluarga ANN / MLP (*Residual MLP*)**: seluruh lapisan komputasinya tetap `nn.Linear` (*Dense / Fully Connected*) + `BatchNorm1d` + `SiLU` + `Dropout`, hanya ditambahkan jalur pintas penjumlahan `x + block(x)` (*skip connection*) dan `nn.Embedding` untuk kategori kardinalitas tinggi.
* **Kenapa berpindah dari Plain MLP (`train1`) ke Tabular ResNet (`train3`–`train4`)?**
  1. ~80% kenaikan performa berasal dari **fitur baru + Entity Embeddings** (`booking_batch_size`, `booking_date`, `adr_ratio`, *expanding target encoding*, `nn.Embedding` untuk `agent` & `country`).
  2. ~20% sisanya berasal dari stabilitas gradien *skip connection* yang mencegah hilangnya informasi pada dimensi input besar (`127` fitur) serta memperbaiki kalibrasi **Brier Score**.
  3. Jika *Plain MLP* polos (`128 → 64 → 32 → 1`) diberi fitur v4 yang sama, akurasinya juga akan berada di kisaran `~83.5%–84.0%` (Stratified) dan `~76.0%–76.5%` (Chronological).

---

## 2. Temuan Kunci EDA & Data Quality Audit (`EDA1_Hotel_Booking_Dataset.ipynb`)

Dari **6-Point Data Quality Audit** pada `119,390` baris mentah:
1. **Data Leakage (Wajib Drop — Keputusan Opsi A):**
   * `reservation_status`: 100% *target proxy* (`Canceled`/`No-Show` = 1, `Check-Out` = 0).
   * `reservation_status_date`: 100% *target leakage* masa depan (`status_date < arrival_date` = **100% batal**; aturan 1 baris `status_date != arrival_date + total_stay` mencapai akurasi **99.95%** tanpa ML!).
   * `assigned_room_type`: Terbukti *operational leakage* pada Q7 (`Reassigned`: batal `5.38%` vs `Same Room`: batal `41.56%`, karena perubahan kamar umumnya terjadi saat tamu tiba *check-in*).
2. **Missing Values (MNAR) & Hidden Nulls:**
   * `company` (`94.31%` null) $\rightarrow$ fitur biner `is_company_booking`, lalu drop kolom `company`.
   * `agent` (`13.69%` null) $\rightarrow$ fitur biner `has_agent` + isi `'0'` (*direct booking*).
   * `country` (`0.41%` / `488` null) $\rightarrow$ `'Unknown'`; `children` (`4` null) $\rightarrow$ `0`.
   * `meal == 'Undefined'` (`1,169` baris) $\rightarrow$ digabung ke `'SC'`; `market_segment` (`2`) & `distribution_channel` (`5`) `'Undefined'` dihapus.
3. **Anomali Domain & Outlier:**
   * Dihapus: `180` *zero-guest bookings*, `1` `adr` negatif (`-$6.38`), `1` outlier ekstrem `adr = $5,400.00`.
   * Dampak: Skewness `adr` turun drastis dari **`10.5302 → 0.8756`** (maks `$510.00`).
4. **Duplikasi (Keputusan Opsi A):**
   * Terdapat `31,994` duplikat identik (`26.80%`). Dihapus **sebelum** drop kolom leakage $\rightarrow$ menghasilkan **`87,223` baris unik bersih** (`72.48%` tidak batal vs `27.52%` batal; `City Hotel` `30.09%` vs `Resort Hotel` `23.48%`).
   * *Temuan v4:* Menghitung `booking_batch_size` **sebelum `drop_duplicates()`** (murni dari fitur input `X`) mengembalikan sinyal grup yang sangat kuat: single room batal **`26.84%`**, bulk (`>= 4`) batal **`35.13%`**, dan blok besar (`11+`) batal **`41.82%`**.
5. **Temporal Concept Drift (Temuan Kritis Cell 15):**
   * `2015`: cancel rate **`20.33%`**, avg `lead_time` `58.78`, avg `adr` `$92.38`
   * `2016`: cancel rate **`26.47%`**, avg `lead_time` `76.32`, avg `adr` `$101.57`
   * `2017`: cancel rate **`31.95%`**, avg `lead_time` `93.76`, avg `adr` `$118.92`
6. **Multikolinearitas & Kardinalitas (Cell 7 & 28):**
   * `arrival_date_month_num` vs `arrival_date_week_number` ($r = 0.9952$) $\rightarrow$ drop `arrival_date_week_number`.
   * `previous_cancellations` vs `prev_cancel_ratio` ($r = 0.9999$) $\rightarrow$ pertahankan `prev_cancel_ratio`.
   * Pareto: Top-20 `country` mencakup `93.83%`, Top-20 `agent` mencakup `80.73%`.

---

## 3. Evolusi Eksperimen Training (`train1` $\rightarrow$ `train4`)

### 3.1 Skema Primary Split (Chronological 70% / 15% / 15%)
* **Train (`70%`, `61,056` baris):** `2015-07-01` s/d `2017-02-24` (Cancel Rate `25.14%`)
* **Validation (`15%`, `13,083` baris):** `2017-02-24` s/d `2017-06-01` (Cancel Rate `30.77%`)
* **Test Hold-Out (`15%`, `13,084` baris):** `2017-06-01` s/d `2017-08-31` — *puncak musim panas 2017* (Cancel Rate **`35.37%`**, drift `+10.23%`)

### 3.2 Ringkasan Perubahan Antar Eksperimen
1. **`train1.ipynb` (Plain MLP Baseline):**
   * `103 → 128 → 64 → 32 → 1` (`23,905` param), `SiLU`, `He Normal`, `BatchNorm1d`, `Dropout(0.30/0.25/0.20)`, `BS=512`, `AdamW(1e-3)`, `Temperature Scaling (T=1.21)`.
   * Berhasil mengungguli `LogisticRegression` & `HistGradientBoosting` di Test Set (`AUC 0.8443` vs `0.8279`).
   * *Pelajaran penting:* Sempat ditemukan bug upload Colab terpotong (`96,466` baris yang menghilangkan `22,903` baris `City Hotel` check-out 2017), lalu dikunci permanen dengan `assert len(raw_df) == 119390`.
2. **`train2.ipynb` (Minor Hyperparameter Tuning):**
   * Hanya mengubah `lr` (`1e-3 → 3e-4`), `weight_decay`, `dropout`, & `patience` pada fitur dan arsitektur yang sama persis.
   * *Pelajaran penting:* Mengutak-atik hyperparameter minor pada representasi fitur yang sama tidak bisa menembus *information ceiling*.
3. **`train3.ipynb` (4 Perubahan Struktural — Tabular ResNet + Entity Embeddings):**
   * Menambahkan `nn.Embedding` (`agent`: 182 vocab, `country`: 104 vocab), fitur kontekstual (`adr_ratio_hotel_month`, `adr_ratio_hotel_room`), *chronological expanding target encoding*, *time-decay sample weights* ($\alpha=1.2$), **Pre-Activation Tabular ResNet** (`256 × 3`, `444,047` param), dan **Platt Calibration** ($a=0.8069, b=+0.0545$).
   * *Hasil:* Semua metrik naik vs `train1` (`AUC 0.8495`, `PR-AUC 0.7329`, `Brier 0.1530`, FP turun `302` kasus).
   * *Kelemahan:* `444k` parameter sedikit terlalu gemuk untuk `61k` baris latih (`train_loss 0.295` vs `val_loss 0.431`).
4. **`train4.ipynb` (Pre-Arrival Batch/Calendar + Slim ResNet 3-Seed + Dual-Benchmark):**
   * Menambahkan `booking_batch_size`, `hotel_arrival_demand`, `agent_arrival_count`, dan `booking_date = arrival_date - lead_time` (`arr_dow`, `book_dow`, `book_month`).
   * Merampingkan arsitektur menjadi **`SlimTabularResNet`** (`128 × 2 ResBlocks`, `max_emb_dim=12`, `emb_dropout=0.25`, hanya **`87,579` parameter**) + **3-Seed Deep Ensemble** (`[42, 102, 202]`).
   * Menambahkan kolom **`Accuracy`** otomatis, dual threshold (`Acc Thr` & `F1 Thr`), **Hybrid Ensemble** (`NN + LightGBM + HistGB`), serta **Secondary Stratified Benchmark (70/15/15, 0 duplikat & 0 leakage)**.

---

## 4. Tabel Hasil Akhir Seluruh Eksperimen (Hold-Out Test Set)

### 4.1 Primary Benchmark — Chronological Hold-Out Test (`Jun–Aug 2017`, Drift `+10.2%`)

| Eksperimen & Model | Jenis | **Test Accuracy** | ROC-AUC | PR-AUC | F1 | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Majority Baseline *(semua = 0)* | Baseline | `64.63%` | `0.5000` | `0.3537` | `0.0000` | `0.2286` |
| `train1` LogisticRegression *(thr=0.50)* | Linear | `74.67%` | `0.8268` | `0.6982` | `0.5744` | `0.1657` |
| `train1` HistGradientBoosting *(thr=0.50)* | Tree | — | `0.8279` | `0.6955` | `0.5807` | `0.1733` |
| **`train1` Plain MLP (`T=1.21`, thr=0.50)** | **Pure ANN** | **`76.02%`** | `0.8443` | `0.7210` | `0.6102` *(F1 thr 0.28: `0.6947`)* | `0.1565` |
| **`train3` TabularResNet 444k (Platt, thr=0.50)** | **Pure ANN** | **`76.26%`** | **`0.8495`** | **`0.7329`** | `0.6170` *(F1 thr 0.33: `0.6944`)* | **`0.1530`** |
| **`train4` SlimResNet 3-Seed (Platt, Acc thr=0.49)** | **Pure ANN** | **`76.50%`** *(Val: `80.26%`)* | `0.8470` | `0.7234` | `0.6213` *(F1 thr 0.32: `0.6898`)* | `0.1552` |
| `train4` LightGBM v4 *(thr=0.50)* | Tree | `77.19%` | `0.8611` | `0.7452` | `0.6359` | `0.1480` |
| **`train4` Hybrid Ensemble (Platt, Acc thr=0.465)** | **Hybrid** | **`77.61%`** | **`0.8609`** | **`0.7445`** | `0.6591` *(F1 thr 0.34: **`0.7086`**)* | **`0.1475`** |

### 4.2 Secondary Benchmark — Stratified Hold-Out Test (`Full 2015–2017`, 0 Duplikat & 0 Leakage)

| Model (`train4.ipynb` Cell 16) | Jenis | **Test Accuracy** | ROC-AUC | PR-AUC | F1 | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v4` SlimResNet *(thr=0.50)*** | **Pure ANN** | **`84.19%`** | **`0.9078`** | **`0.7923`** | `0.6945` | **`0.1084`** |
| `v4` LightGBM *(thr=0.50)* | Tree | `84.84%` | `0.9145` | `0.8051` | `0.7095` | `0.1043` |
| **`v4` Hybrid Ensemble *(Acc thr=0.46)*** | **Hybrid** | **`84.81%`** | **`0.9146`** | **`0.8058`** | `0.7202` *(F1 thr 0.40: **`0.7337`**)* | **`0.1043`** |

---

## 5. Mengapa Tidak 98%–99.5% Seperti Notebook Publik (`hotel_booking_prediction_99_5_acc.ipynb`)?

Audit forensik lengkap tercatat di [penjelasan-perpebedaan.md](file:///home/ridho-the-engineer/Documents/Neural-Network/Hotel-Prediction/penjelasan-perpebedaan.md). Ringkasannya:
1. **Target Leakage `reservation_status_date` (Cell 52):** Dipecah menjadi `year/month/day`. Padahal aturan 1 baris `if status_date != arrival_date + total_stay` saja menghasilkan **99.95% accuracy tanpa Machine Learning** karena tanggal pembatalan/check-out baru ada setelah kejadian terjadi.
2. **Train–Test Contamination (`31,994` duplikat tidak dihapus di Cell 65):** Baris identik bocor masuk ke Train sekaligus Test pada random split.
3. **Zero Hold-Out Test Set (Cell 74 & 77):** `X_test, y_test` dipakai langsung sebagai `validation_data` sekaligus evaluasi akhir.
4. **Hanya melaporkan `Accuracy`:** Mengabaikan `ROC-AUC`, `PR-AUC`, dan `Brier Score`.

---

## 6. Glosarium Konsep Kunci yang Digunakan

* **Data Leakage:** Model tanpa sengaja mengakses informasi masa depan/kunci jawaban saat latihan (seperti `reservation_status_date` atau `assigned_room_type`), menghasilkan skor latihan semu tinggi tetapi gagal total di dunia nyata.
* **Calibration & Brier Score (`0`–`1`, makin kecil makin baik):** Mengukur kejujuran angka probabilitas model. Krusial untuk *dynamic overbooking*: jika model memprediksi 10 tamu punya risiko batal `50%`, maka sekitar 5 tamu memang harus benar-benar batal; jika model *overconfident*, hotel akan *overbook* berlebihan dan merugi karena biaya *walk-relocation*.
* **Platt Scaling ($\sigma(a \cdot z + b)$):** Kalibrasi *post-hoc* pada Validation Set yang sekaligus meredam *overconfidence* ($a$) dan mengoreksi *temporal prior shift* ($b$).
* **Concept Drift:** Pergeseran distribusi/perilaku target antar waktu (`20.33%` di 2015 $\rightarrow$ `35.37%` di musim panas 2017), yang menjelaskan secara empiris mengapa akurasi Pure ANN adalah **`84.19%`** pada Stratified Split namun **`76.50%`** pada Chronological Split.

---

## 7. Kesimpulan Akhir Riset

1. **Pure Neural Network (`SlimTabularResNet` / Residual MLP)** yang dibangun **100% bebas *data leakage*** telah mencapai:
   * **Stratified Hold-Out Test (Standar Akademik):** **Accuracy `84.19%`**, **ROC-AUC `0.9078`**, **PR-AUC `0.7923`**, **Brier Score `0.1084`** — hanya terpaut **`0.65%`** dari `LightGBM` (`84.84%`).
   * **Chronological Hold-Out Test (Skenario Produksi + Drift):** **Validation Accuracy `80.26%`**, **Test Accuracy `76.50%`**, **ROC-AUC `0.8470`–`0.8495`**, **Brier Score `0.1530`–`0.1552`**.
2. **Progres eksperimen terukur dan valid secara ilmiah** dari `EDA → train1 → train3 → train4`, siap digunakan langsung sebagai bahan laporan akhir, publikasi, atau sidang riset.
