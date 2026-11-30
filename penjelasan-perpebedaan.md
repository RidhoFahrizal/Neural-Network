# Analisis Forensik Perbedaan Performa: `train3.ipynb` (~85% ROC-AUC) vs `hotel_booking_prediction_99_5_acc.ipynb` (98.2%–99.5% Accuracy)

Dokumen ini membedah secara spesifik (sel demi sel dan berbasis bukti kuantitatif langsung dari [hotel_bookings.csv](file:///home/ridho-the-engineer/Documents/Neural-Network/Hotel-Prediction/hotel_bookings.csv)) mengapa [hotel_booking_prediction_99_5_acc.ipynb](file:///home/ridho-the-engineer/Documents/Neural-Network/Hotel-Prediction/train/hotel_booking_prediction_99_5_acc.ipynb) menghasilkan akurasi **98.20%–99.5%**, sementara pipeline riset kita ([train1.ipynb](file:///home/ridho-the-engineer/Documents/Neural-Network/Hotel-Prediction/train/train1.ipynb) & [train3.ipynb](file:///home/ridho-the-engineer/Documents/Neural-Network/Hotel-Prediction/train/train3.ipynb)) berada di kisaran **ROC-AUC `0.8495` / PR-AUC `0.7329` / Brier Score `0.1530`**.

> [!CAUTION]
> **Kesimpulan Utama:** Akurasi `98.2%–99.5%` pada [hotel_booking_prediction_99_5_acc.ipynb](file:///home/ridho-the-engineer/Documents/Neural-Network/Hotel-Prediction/train/hotel_booking_prediction_99_5_acc.ipynb) adalah **akurasi semu (*illusive accuracy*) akibat 5 pelanggaran metodologi Machine Learning**, terutama **Target Data Leakage fatal pada `reservation_status_date`** yang membuat model "menyontek masa depan". Model tersebut **0% dapat digunakan di produksi** saat reservasi baru masuk.

---

## 1. Pelanggaran Kritis #1 — Target Leakage `reservation_status_date` (Penyebab Utama Lonjakan 98%+)

### 1.1 Bukti Kode di `hotel_booking_prediction_99_5_acc.ipynb`
Pada **Cell 48**, penulis menghapus `reservation_status`, **tetapi tidak menghapus `reservation_status_date`**:
```python
# Cell 48
useless_col = ['days_in_waiting_list', 'arrival_date_year', 'arrival_date_year',
               'assigned_room_type', 'booking_changes', 'reservation_status',
               'country', 'days_in_waiting_list']
df.drop(useless_col, axis = 1, inplace = True)
```
Lalu pada **Cell 50 & Cell 52**, `reservation_status_date` justru dipecah menjadi 3 fitur input model (`year`, `month`, `day`), sementara fitur tanggal kedatangan (`arrival_date_week_number`, `arrival_date_day_of_month`, `stays_in_weekend_nights`, `stays_in_week_nights`) tetap dipertahankan di `num_df` (**Cell 58**):
```python
# Cell 52
cat_df['reservation_status_date'] = pd.to_datetime(cat_df['reservation_status_date'])
cat_df['year']  = cat_df['reservation_status_date'].dt.year
cat_df['month'] = cat_df['reservation_status_date'].dt.month
cat_df['day']   = cat_df['reservation_status_date'].dt.day
```

### 1.2 Bukti Forensik Matematis dari 119,390 Baris `hotel_bookings.csv`
Secara definisi sistem PMS (*Property Management System*) hotel:
* Jika tamu **TIDAK BATAL (`is_canceled = 0`, Check-Out):** `reservation_status_date` adalah **tanggal tamu *check-out***, yaitu tepat `arrival_date + total_stay` ($\ge$ tanggal kedatangan).
* Jika tamu **BATAL (`is_canceled = 1`, Canceled/No-Show):** `reservation_status_date` adalah **tanggal tamu membatalkan reservasi** ($\le$ tanggal kedatangan, sering berbulan-bulan sebelumnya).

Audit eksak terhadap seluruh **119,390 baris** di [hotel_bookings.csv](file:///home/ridho-the-engineer/Documents/Neural-Network/Hotel-Prediction/hotel_bookings.csv) membuktikan:

| Kondisi Relasi Tanggal | `is_canceled = 0` (Check-Out) | `is_canceled = 1` (Canceled/No-Show) | Probabilitas Batal |
| :--- | :---: | :---: | :---: |
| **`reservation_status_date < arrival_date`** | **`0`** | **`42,137`** | **100.00%** |
| **`reservation_status_date > arrival_date`** | **`74,460`** | **`0`** | **0.00%** |
| **`reservation_status_date == arrival_date`** | `706` *(day-use 0 malam)* | `2,087` *(batal hari-H / No-Show)* | `74.72%` |
| **`reservation_status_date.year == 2014`** *(Cell 56)* | **`0`** | **`181`** | **100.00%** |

**Pembuktian Tanpa Machine Learning (Cukup 1 Baris `if/else`):**
1. Aturan 1 baris `if status_date < arrival_date: cancel else: not_cancel` menghasilkan akurasi **`117,303 / 119,390 = 98.25%`** — hampir identik persis dengan akurasi ANN `98.20%` pada **Cell 77** notebook tersebut!
2. Aturan 1 baris `if status_date != (arrival_date + total_stay): cancel else: not_cancel` menghasilkan akurasi **`119,328 / 119,390 = 99.95%`**!

### 1.3 Mengapa Ini Fatal di Dunia Nyata?
Saat tamu baru membuat reservasi (*at booking time*), **tanggal kapan tamu akan membatalkan atau *check-out* belum pernah terjadi**. Memasukkan `reservation_status_date` sama saja dengan memasukkan kunci jawaban ke dalam soal ujian.  
Di [train1.ipynb](file:///home/ridho-the-engineer/Documents/Neural-Network/Hotel-Prediction/train/train1.ipynb) & [train3.ipynb](file:///home/ridho-the-engineer/Documents/Neural-Network/Hotel-Prediction/train/train3.ipynb), ketiga kolom *leakage* (`reservation_status`, `reservation_status_date`, dan `assigned_room_type`) **dihapus sejak awal dan dikunci dengan `assert`**.

---

## 2. Pelanggaran Kritis #2 — Train–Test Contamination dari 31,994 Baris Duplikat

* **Di `hotel_booking_prediction_99_5_acc.ipynb` (Cell 9–10 & Cell 65):**
  * Hanya menghapus `180` baris *zero-guest* $\rightarrow$ menyisakan **`119,210` baris**.
  * **Tidak pernah menjalankan `drop_duplicates()`**, sehingga **`31,994` baris duplikat identik (`26.80%` dataset)** dibiarkan utuh.
  * Saat dipecah acak (`train_test_split(X, y, test_size=0.30)` di **Cell 66 & 73**), puluhan ribu baris yang 100% sama terpecah masuk ke `X_train` sekaligus `X_test`. Model cukup menghafal baris di *train* untuk menebak salinannya di *test*.
* **Di `train3.ipynb` (Cell 3):**
  * Menjalankan `drop_duplicates()` sebelum pembuangan kolom *leakage* $\rightarrow$ menyisakan **`87,223` baris unik** (`0%` duplikasi lintas split).

---

## 3. Pelanggaran Kritis #3 — Temporal Leakage (Random Split) & Tidak Ada Hold-Out Test Set

* **Di `hotel_booking_prediction_99_5_acc.ipynb` (Cell 73, 74, 77):**
  1. **Random Split Lintas Tahun:** Menggunakan `train_test_split` acak sehingga pola musim panas 2017 ikut melatih model untuk menguji 2015–2017. Risiko *temporal concept drift* tertutup rapat.
  2. **Validation Set = Test Set (Zero Hold-Out):**
     ```python
     # Cell 74
     model_history = model.fit(X_train, y_train, validation_data = (X_test, y_test), epochs = 100)
     # Cell 77
     acc_ann = model.evaluate(X_test, y_test)[1]
     ```
     `X_test` yang sama dipakai sebagai pemantau validasi selama 100 epoch sekaligus sebagai nilai ujian akhir. Tidak ada data *unseen hold-out* yang benar-benar terpisah.
* **Di `train3.ipynb` (Cell 5):**
  1. **Chronological Split 70% / 15% / 15%:**
     * **Train (`70%`, `61,056` baris):** `2015-07-01` s/d `2017-02-24` (Cancel Rate `25.14%`)
     * **Validation (`15%`, `13,083` baris):** `2017-02-24` s/d `2017-06-01` (Cancel Rate `30.77%`)
     * **Test Hold-Out (`15%`, `13,084` baris):** `2017-06-01` s/d `2017-08-31` — **100% puncak musim panas 2017** (Cancel Rate `35.37%`, naik `+10.23%` dari Train!)
  2. Test Set **terkunci** dan hanya dievaluasi **satu kali** di akhir setelah seluruh *checkpoint*, kalibrasi, dan *threshold* dikunci pada Validation Set.

---

## 4. Pelanggaran Teknis #4 — Kesalahan Preprocessing, Encoding & Arsitektur NN

| Lokasi Sel di `99_5_acc.ipynb` | Kesalahan Teknis Spesifik | Cara Benar di `train3.ipynb` |
| :--- | :--- | :--- |
| **Cell 7** | `df.fillna(0, inplace=True)` menimpa kolom teks `country` yang null menjadi angka `0` (mencampur tipe data). | Imputasi berbasis semantik MNAR: `country → 'Unknown'`, `has_agent` (1/0), `is_company_booking` (1/0), `meal 'Undefined' → 'SC'`. |
| **Cell 48** | Duplikasi nama kolom di `useless_col` (`'days_in_waiting_list'` & `'arrival_date_year'` ditulis 2×) dan membuang fitur sinyal kuat (`country`, `booking_changes`). | Pruning berbasis bukti multikolinearitas EDA (`arrival_date_week_number` $r=0.9952$, `previous_cancellations` $r=0.9999$), mempertahankan `country` & `booking_changes`. |
| **Cell 56** | **Ordinal mapping arbitrer** untuk kategori nominal (`market_segment: 0..7`, `reserved_room_type: 0..8`, `deposit_type: 0, 1, 3` — melompati angka `2`). Memberi asumsi jarak numerik palsu pada `Dense` layer. | **Entity Embeddings (`nn.Embedding`)** untuk 12 kolom kategorikal (`min_freq >= 5`, termasuk `182` vocab `agent` & `104` vocab `country`) + `Embedding Dropout(0.15)`. |
| **Cell 60** | `np.log(num_df['agent'] + 1)` dan `np.log(num_df['company'] + 1)` — memperlakukan **nomor ID agen/perusahaan** seolah-olah besaran matematis kontinu lalu di-log. Juga `np.log(adr + 1)` menghasilkan `NaN` karena terdapat `adr = -6.38`. | `agent` diperlakukan sebagai kategori (`nn.Embedding` + *expanding target encoding* + *log frequency*); `adr < 0` & outlier `adr >= 1000` (`$5400`) dibersihkan lebih dulu. |
| **Cell 62** | `num_df['adr'].fillna(num_df['adr'].mean())` dihitung pada **seluruh dataset sebelum split** (*preprocessing leakage*). | Seluruh scaler, median relatif `adr`, *expanding target encoding*, dan vocab embedding di-`fit` **eksklusif pada `X_train`**. |
| **Cell 72 & 74** | `to_categorical(y)` (2 kolom) dipasangkan dengan `Dense(2, activation='sigmoid')` + `binary_crossentropy` (inkonsisten untuk klasifikasi biner; probabilitas 2 output tidak dijamin berjumlah 1). Tidak ada `BatchNorm`, `Dropout`, `EarlyStopping`, `LR Scheduler`, maupun `ModelCheckpoint`. | **Pre-Activation Tabular ResNet** (`3 × ResBlock(256)` + `BatchNorm1d` + `SiLU` + `He Normal` + `Dropout`) dengan 1 output logit + `BCEWithLogitsLoss`, *Time-Decay Sample Weights*, `CosineAnnealingLR`, `Gradient Clipping`, `EarlyStopping`, & Dual `ModelCheckpoint`. |

---

## 5. Pelanggaran Metodologi #5 — Evaluasi Hanya Mengandalkan `Accuracy`

* **`hotel_booking_prediction_99_5_acc.ipynb`:** Hanya melaporkan **1 angka (`accuracy = 0.9820`)**. Tidak ada `ROC-AUC`, `PR-AUC`, `Confusion Matrix` biaya operasional, maupun `Brier Score`.
* **`train3.ipynb`:** Mengevaluasi aspek yang benar-benar dibutuhkan manajemen pendapatan hotel (*Revenue Management*):
  * **ROC-AUC (`0.8495`):** Kualitas pemeringkatan risiko pembatalan lintas semua *threshold*.
  * **PR-AUC (`0.7329`):** Fokus pada kelas positif minoritas (`is_canceled = 1`).
  * **Brier Score (`0.1530` setelah Platt Scaling $a=0.8069, b=+0.0545$):** Menjamin kejujuran angka probabilitas agar aman dijadikan dasar kalkulasi **Dynamic Overbooking** (mengalahkan `HistGradientBoosting v3` `0.1564` dan `LogisticRegression v3` `0.1628`).
  * **Threshold Optimization (`thr = 0.3319` di Validation Set) & Confusion Matrix:** Memetakan secara eksplisit trade-off **False Negative (`1,080` kamar kosong)** vs **False Positive (`2,043` risiko *walk-relocation*)**.

---

## 6. Matriks Perbandingan Lengkap (Side-by-Side)

| Dimensi Evaluasi | `hotel_booking_prediction_99_5_acc.ipynb` | `train3.ipynb` (Riset Kita) |
| :--- | :--- | :--- |
| **Jumlah Baris Efektif** | `119,210` *(termasuk `31,994` duplikat)* | `87,223` *(`0` duplikat, `0` outlier ADR ekstrem)* |
| **Target Leakage (`reservation_status_date`)** | **ADA (Cell 52)** — menyumbang `98.25%–99.95%` aturan `if/else` | **BERSIH** — dibuang & diverifikasi `assert` |
| **Operational Leakage (`assigned_room_type`)** | Dibuang (Cell 48) | Dibuang & dibuktikan empiris di EDA Q7 (`5.38%` vs `41.56%`) |
| **Split Strategy** | Random 70/30 (`validation_data = X_test`) | Chronological **70/15/15** (Train 2015–Feb 2017, Val Feb–Jun 2017, Test Hold-Out Jun–Agu 2017) |
| **Penanganan Concept Drift** | Diabaikan (tersembunyi oleh *random split*) | Eksplisit: *Time-Decay Sample Weights* ($\alpha=1.2$) + *Platt Calibration* |
| **Representasi Kategori Tinggi (`agent`, `country`)** | `country` dibuang; `agent` di-`log()` sebagai angka | `nn.Embedding` (`182` agent, `104` country) + *Expanding Target Encoding* + *Log Frequency* |
| **Metrik Utama (Hold-Out Test)** | `Accuracy: 98.20%` *(tidak valid/bocor)* | **ROC-AUC: `0.8495`** \| **PR-AUC: `0.7329`** \| **Brier: `0.1530`** \| **F1: `0.6944`** |
| **Kelayakan Produksi & Ilmiah** | **TIDAK LAYAK** (gagal total pada booking baru) | **LAYAK & VALID** (jujur, terkalibrasi, bebas leakage) |

---

## 7. Argumen Siap Pakai untuk Laporan / Sidang Riset

> *"Dalam literatur/repositori publik pada dataset Hotel Booking Demand, banyak model mengklaim akurasi `98%–99.5%`. Audit forensik kami membuktikan bahwa skor tersebut bukan berasal dari keunggulan arsitektur, melainkan dari **target data leakage** pada fitur `reservation_status_date` (aturan satu baris `status_date != arrival_date + total_stay` saja mencapai akurasi `99.95%` tanpa machine learning) serta **train–test contamination** dari `31,994` baris duplikat pada random split. Setelah seluruh sumber kebocoran dieliminasi dan dievaluasi secara ketat pada **Chronological Hold-Out Split 70/15/15** (menguji puncak musim panas 2017 dengan lonjakan cancel rate `+10.23%`), model **Tabular ResNet + Entity Embeddings + Platt Calibration** kami mencapai **ROC-AUC `0.8495`**, **PR-AUC `0.7329`**, dan **Brier Score terbaik `0.1530`** — merepresentasikan performa prediktif riil yang valid untuk implementasi sistem dynamic overbooking perhotelan."*
