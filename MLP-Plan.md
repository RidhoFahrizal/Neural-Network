# MLP Training & Preprocessing Plan (`MLP-Plan.md`)

**Proyek:** Prediksi Pembatalan Reservasi Hotel (`is_canceled`) menggunakan Multilayer Perceptron (MLP)  
**Sumber Data & Temuan EDA:** [EDA1_Hotel_Booking_Dataset.ipynb](file:///home/ridho-the-engineer/Documents/Neural-Network/Hotel-Prediction/eda/EDA1_Hotel_Booking_Dataset.ipynb) (`cleaned_df`: `87,223` baris, target `72.48%` Not Canceled vs `27.52%` Canceled)  
**Referensi Alur:** [Problem-Definition.md](file:///home/ridho-the-engineer/Documents/Neural-Network/Hotel-Prediction/Problem-Definition.md) & [workflow.md](file:///home/ridho-the-engineer/Documents/Neural-Network/Hotel-Prediction/workflow.md)

---

## 1. End-to-End Pipeline Architecture

```mermaid
flowchart LR
    A["cleaned_df<br/>(87,223 rows)"] --> B["Deterministic Feature Eng<br/>& Pruning"]
    B --> C["Data Split<br/>70% Train / 15% Val / 15% Test"]
    C --> D["ColumnTransformer<br/>(FIT on Train ONLY)"]
    D --> E["MLP: Input -> 128 -> 64 -> 32 -> 1<br/>SiLU + He Init + BN + Dropout"]
    E --> F["Training Loop<br/>BS=512, Max 100 Epochs<br/>EarlyStopping + Checkpoint"]
    F --> G["Validation Tuning<br/>Threshold & Calibration"]
    G --> H["Final Test Evaluation<br/>Yellowbrick + ROC/PR-AUC +<br/>Confusion Matrix + Brier Score"]
```

---

## 2. Data Splitting Strategy (`70% / 15% / 15%`)

Berdasarkan **Cell 15 EDA**, terdapat *concept drift* nyata antar tahun (`2015`: cancel `20.33%` $\rightarrow$ `2016`: `26.47%` $\rightarrow$ `2017`: `31.95%`).

* **Proporsi Split:**
  * **Train Set:** `70%` ($\approx 61,056$ baris) — untuk pelatihan bobot MLP & `fit()` preprocessor.
  * **Validation Set:** `15%` ($\approx 13,083$ baris) — untuk `EarlyStopping`, `ModelCheckpoint`, `ReduceLROnPlateau`, tuning *decision threshold*, dan kalibrasi probabilitas.
  * **Test Set:** `15%` ($\approx 13,084$ baris) — **terkunci (*hold-out*)**, hanya disentuh sekali di evaluasi akhir.
* **Rekomendasi Implementasi Split:**
  * **Primary (Temporal / Chronological 70/15/15):** Urutkan data berdasarkan tanggal kedatangan (`arrival_date_year`, `arrival_date_month_num`, `arrival_date_day_of_month`), lalu potong tepat di indeks `70%` dan `85%`. Ini mensimulasikan skenario produksi nyata (memprediksi reservasi masa depan dari histori masa lalu).
  * **Secondary Benchmark (Stratified Random 70/15/15, `random_state=42`):** Opsional dijalankan sebagai pembanding untuk mengukur seberapa besar dampak *concept drift* terhadap penurunan ROC-AUC & Brier Score.
* **Reproducibility:** Kunci seluruh *random seed* (`SEED = 42`) untuk Python, NumPy, dan framework DL.

---

## 3. Preprocessing Plan (Berbasis Temuan EDA)

### 3.1 Tahap A — Feature Engineering & Pruning (Deterministik, Bebas Statistik)
Diterapkan identik ke seluruh baris sebelum/sesudah split karena tidak menggunakan statistik agregat:

1. **Fitur Komposit Baru (Bukti Cell 18, 23, 24, 26):**
   * `total_guests = adults + children + babies`
   * `total_stay = stays_in_weekend_nights + stays_in_week_nights`
   * `total_booking_value = adr * total_stay` *(Spearman `0.1563`, lebih kuat dari `adr` & `total_stay` terpisah)*
   * `prev_cancel_ratio = previous_cancellations / (previous_cancellations + previous_bookings_not_canceled + 1)`
2. **Flag Biner (*Zero-Inflated* & Sinyal Pemisah Kuat):**
   * `was_on_waiting_list = (days_in_waiting_list > 0).astype(int)` *(Cell 18: `p99 = 0`, skew `19.47`)*
   * `needs_parking = (required_car_parking_spaces > 0).astype(int)` *(Cell 23: mean saat batal = `0.0000`)*
   * `has_special_requests = (total_of_special_requests > 0).astype(int)`
   * `is_zero_adr = (adr == 0).astype(int)` & `is_day_use = (total_stay == 0).astype(int)`
3. **Cyclical Time Encoding (Untuk Kontinuitas Kalender di MLP):**
   * `month_sin = np.sin(2 * np.pi * month_num / 12)`, `month_cos = np.cos(2 * np.pi * month_num / 12)`
   * `day_sin = np.sin(2 * np.pi * arrival_date_day_of_month / 31)`, `day_cos = np.cos(2 * np.pi * arrival_date_day_of_month / 31)`
4. **Feature Pruning (Bukti Multikolinearitas Cell 28 & Drift Cell 15):**
   * **Drop `arrival_date_week_number`:** Spearman dengan bulan = `0.9952`.
   * **Drop `previous_cancellations`:** Spearman dengan `prev_cancel_ratio` = `0.9999`.
   * **Drop `arrival_date_year`:** Hanya dipakai untuk mengurutkan *Temporal Split*, tidak masuk ke fitur model agar tidak gagal ekstrapolasi di tahun mendatang.
   * **Drop kolom tanggal mentah:** `arrival_date_month`, `arrival_date_month_num`, `arrival_date_day_of_month` (sudah diwakili sin/cos).

### 3.2 Tahap B — `ColumnTransformer` (WAJIB `fit` Hanya pada `X_train`)

| Grup Fitur | Daftar Kolom | Transformasi (`fit` di Train) | Alasan Teknis (Dari EDA) |
| :--- | :--- | :--- | :--- |
| **1. Heavy Right-Skew Numerical** | `lead_time`, `total_stay`, `stays_in_weekend_nights`, `stays_in_week_nights`, `total_booking_value`, `days_in_waiting_list`, `booking_changes`, `previous_bookings_not_canceled` | `FunctionTransformer(np.log1p)` $\rightarrow$ `StandardScaler()` | Skewness $> 1.0$ (hingga `19.47`). **Tidak memakai `RobustScaler`** karena fitur *zero-inflated* memiliki `IQR = 0`. |
| **2. Low-Skew Numerical** | `adr`, `adults`, `children`, `babies`, `total_guests`, `total_of_special_requests`, `required_car_parking_spaces`, `prev_cancel_ratio` | `StandardScaler()` | Setelah cleaning `$5400`, skewness `adr` turun ke `0.876` (max `$510`), aman langsung distandarisasi. |
| **3. Binary & Cyclical** | `is_repeated_guest`, `has_agent`, `is_company_booking`, `was_on_waiting_list`, `needs_parking`, `has_special_requests`, `is_zero_adr`, `is_day_use`, `month_sin`, `month_cos`, `day_sin`, `day_cos` | `passthrough` | Sudah berada di rentang `[0, 1]` atau `[-1, 1]`. |
| **4. Low-Cardinality Categorical** | `hotel`, `meal`, `market_segment`, `distribution_channel`, `deposit_type`, `customer_type` | `OneHotEncoder(handle_unknown='ignore', sparse_output=False)` | Kardinalitas kecil (`2–7` kelas), bebas risiko ledakan dimensi. |
| **5. Rare-Tail Room Type** | `reserved_room_type` | `OneHotEncoder(min_frequency=10, handle_unknown='ignore', sparse_output=False)` | Audit Cell 5: 10 kelas dengan 1 kelas `< 10` baris otomatis digabung. |
| **6. High-Cardinality Categorical** | `country`, `agent` | `OneHotEncoder(max_categories=21, handle_unknown='ignore', sparse_output=False)` | Pareto Cell 7: **Top-20 `country`** cover `93.83%`, **Top-20 `agent`** cover `80.73%`. Sisanya masuk `'Other'`. |

* **Output Akhir Preprocessor:** Konversi matriks hasil transformasi ke **`np.float32`** dan simpan pipeline ke disk (`artifacts/preprocessor.joblib`).

---

## 4. MLP Model Architecture Specification

Arsitektur mengikuti spesifikasi tepat: **`Input → 128 → 64 → 32 → 1`**.

| Layer | Dimensi | Weight Initialization | Normalization | Activation | Regularization |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Input** | `D` *(hasil ColumnTransformer, $\approx 95$ fitur)* | — | — | — | — |
| **Hidden Block 1** | `D → 128` | **He Normal** (`kaiming_normal_` / `he_normal`) | `BatchNorm1d(128)` | **`SiLU`** | `Dropout(0.30)` |
| **Hidden Block 2** | `128 → 64` | **He Normal** | `BatchNorm1d(64)` | **`SiLU`** | `Dropout(0.25)` |
| **Hidden Block 3** | `64 → 32` | **He Normal** | `BatchNorm1d(32)` | **`SiLU`** | `Dropout(0.20)` |
| **Output Layer** | `32 → 1` | Xavier / Glorot Normal | — | `Sigmoid` *(atau Raw Logit + `BCEWithLogitsLoss`)* | — |

### Catatan Teknis Implementasi Arsitektur
* **Urutan dalam setiap Hidden Block:** `Linear / Dense (use_bias=False)` $\rightarrow$ `BatchNorm` $\rightarrow$ `SiLU` $\rightarrow$ `Dropout`. *(Bias dimatikan pada `Linear` tepat sebelum `BatchNorm` karena parameter $\beta$ di `BatchNorm` sudah menggantikan bias).*
* **He Initialization + SiLU:** `He Normal` menjaga varians aktivasi tetap stabil saat sinyal melewati fungsi aktivasi non-linear satu-sisi seperti `ReLU`/`SiLU`, mencegah *vanishing/exploding gradients* di epoch awal.
* **Dropout Gradual (`0.30 → 0.25 → 0.20`):** Regularisasi lebih kuat di lapisan lebar (yang paling rentan menghafal *noise*) dan mengecil mendekati *output layer*.

---

## 5. Hyperparameters, Training Duration & Model Checkpoint

| Komponen | Konfigurasi | Alasan Engineering |
| :--- | :--- | :--- |
| **Batch Size** | `512` | Gradien stabil pada ~61 ribu sampel latih sekaligus memanfaatkan vektorisasi CPU/GPU secara efisien ($\approx 120$ step/epoch). |
| **Max Epochs** | `100` | Batas atas yang cukup longgar agar konvergensi dikendalikan penuh oleh `EarlyStopping`. |
| **Optimizer** | `AdamW(lr=1e-3, weight_decay=1e-4)` | Konvergensi cepat pada data tabular dengan *decoupled L2 regularization* yang bersih. |
| **LR Scheduler** | `ReduceLROnPlateau(mode='min', factor=0.5, patience=4, min_lr=1e-6)` | Otomatis menurunkan *learning rate* saat `val_loss` melandai agar bobot bisa masuk ke lembah minimum lebih presisi. |
| **Loss Function** | `Binary Cross-Entropy` (`BCEWithLogitsLoss` / `BinaryCrossentropy`) | **Skenario Utama (Unweighted BCE):** Menjaga kalibrasi probabilitas alami agar **Brier Score** optimal.<br>**Eksperimen Pembanding:** Uji `pos_weight = n_neg / n_pos` ($\approx 2.63$) dan bandingkan trade-off antara Recall vs Brier Score. |
| **Early Stopping** | `monitor='val_loss'`, `patience=10`, `min_delta=1e-4`, `restore_best_weights=True` | Menghentikan training otomatis begitu mulai *overfitting*. |
| **Model Checkpoint** | Simpan 2 checkpoint terpisah:<br>1. `best_mlp_valloss.pt/.keras` *(berdasarkan `val_loss` terendah)*<br>2. `best_mlp_rocauc.pt/.keras` *(berdasarkan `val_roc_auc` tertinggi)* | **`val_loss` terendah** biasanya menghasilkan probabilitas paling terkalibrasi (terbaik untuk **Brier Score / Dynamic Overbooking**), sedangkan **`val_roc_auc` tertinggi** memaksimalkan kemampuan ranking risiko. Menyimpan keduanya memungkinkan pemilihan final berbasis data. |

---

## 6. Evaluation & Best Practices Plan (Termasuk Yellowbrick)

### 6.1 Baseline Pembanding (Wajib)
Sebelum menilai performa MLP, latih dua model pembanding pada **split 70/15/15 dan `ColumnTransformer` yang sama persis**:
1. `LogisticRegression(max_iter=1000)` *(baseline linear)*
2. `LightGBM` / `HistGradientBoostingClassifier` *(baseline tabular tree-based)*

### 6.2 Integrasi Yellowbrick dengan MLP (`SklearnMLPWrapper`)
> [!IMPORTANT]
> **Catatan Penting Yellowbrick:** Library `yellowbrick` membutuhkan estimator yang mematuhi kontrak **scikit-learn** (`BaseEstimator`, `ClassifierMixin`, `classes_ = np.array([0, 1])`, metode `predict()` dan `predict_proba()`).  
> Agar seluruh visualizer Yellowbrick berjalan mulus tanpa error pada model PyTorch atau Keras, bungkus model MLP terlatih dengan *adapter* tipis berikut:

```python
from sklearn.base import BaseEstimator, ClassifierMixin
import numpy as np

class SklearnMLPWrapper(BaseEstimator, ClassifierMixin):
    _estimator_type = "classifier"

    def __init__(self, model, predict_proba_fn, threshold=0.5):
        self.model = model
        self.predict_proba_fn = predict_proba_fn
        self.threshold = threshold
        self.classes_ = np.array([0, 1])

    def fit(self, X, y=None):
        # Model sudah dilatih; flag is_fitted untuk Yellowbrick (is_fitted=True)
        self.is_fitted_ = True
        return self

    def predict_proba(self, X):
        p1 = np.asarray(self.predict_proba_fn(self.model, X)).reshape(-1)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= self.threshold).astype(int)
```

### 6.3 Daftar Metrik & Visualisasi Evaluasi

| Kategori | Implementasi / Tools | Tujuan Evaluasi |
| :--- | :--- | :--- |
| **1. Training Diagnostics** | Kurva `Train vs Val Loss` dan `Train vs Val ROC-AUC` per epoch (ditandai garis vertikal epoch terbaik) | Memverifikasi konvergensi, efektivitas `EarlyStopping`, dan tidak adanya *overfitting* parah. |
| **2. ROC-AUC** | `sklearn.metrics.roc_auc_score` + **Yellowbrick `ROCAUC(wrapper, is_fitted=True, binary=True)`** | Mengukur kualitas pemeringkatan risiko batal lintas semua *threshold*. |
| **3. PR-AUC** | `sklearn.metrics.average_precision_score` + **Yellowbrick `PrecisionRecallCurve(wrapper, is_fitted=True)`** | Evaluasi fokus pada kelas positif minoritas (`is_canceled = 1`, 27.52%). |
| **4. Threshold Optimization** | **Yellowbrick `DiscriminationThreshold(wrapper, is_fitted=True)`** *(dijalankan pada **Validation Set**, BUKAN Test Set!)* | Menemukan *decision threshold* optimal untuk F1 / bisnis *overbooking* tanpa membocorkan Test Set. |
| **5. Confusion Matrix & Classification Report** | **Yellowbrick `ConfusionMatrix`** & **`ClassificationReport`** pada Test Set (bandingkan threshold `0.50` vs threshold optimal dari Validation Set) | Mengukur jumlah aktual **False Negative** (kamar kosong) vs **False Positive** (risiko *walk-relocation*). |
| **6. Brier Score & Calibration** | `sklearn.metrics.brier_score_loss` + `CalibrationDisplay.from_predictions` *(Reliability Diagram 10 bins)* | Memastikan angka probabilitas MLP jujur secara empiris. Jika Brier Score belum optimal, lakukan kalibrasi *post-hoc* (**Temperature Scaling** / **Isotonic Regression**) yang di-`fit` pada **Validation Set** lalu dievaluasi pada **Test Set**. |

---

## 7. Struktur Eksekusi di `train/train1.ipynb`

Urutan sel yang akan dibangun pada tahap implementasi:
1. **Cell 1:** Centralized Imports, Seed Locking (`SEED = 42`), dan deteksi GPU/CPU.
2. **Cell 2:** Load `hotel_bookings.csv` + `clean_hotel_bookings()` + Deterministic Feature Engineering & Pruning.
3. **Cell 3:** Chronological Split `70% / 15% / 15%` + Verifikasi rentang tanggal & proporsi target tiap split.
4. **Cell 4:** Build & `fit` `ColumnTransformer` hanya pada `X_train` $\rightarrow$ `transform` ke Train/Val/Test (`float32`) + simpan `preprocessor.joblib`.
5. **Cell 5:** Baseline Benchmarking (`LogisticRegression` + `HistGradientBoostingClassifier`) — catat ROC-AUC, PR-AUC, F1, Brier Score.
6. **Cell 6:** Definisi Arsitektur MLP (`Input → 128 → 64 → 32 → 1`, `SiLU`, `He Normal`, `BatchNorm`, `Dropout(0.30/0.25/0.20)`).
7. **Cell 7:** Training Loop (`batch_size=512`, `max_epochs=100`, `AdamW`, `ReduceLROnPlateau`, `EarlyStopping`, `ModelCheckpoint` untuk `val_loss` & `val_roc_auc`) + Plot kurva belajar.
8. **Cell 8:** Validation Analysis — Threshold Optimization (`Yellowbrick DiscriminationThreshold`) & Calibration check (*Temperature Scaling* jika perlu).
9. **Cell 9:** Final Test Set Evaluation — `SklearnMLPWrapper` + Yellowbrick (`ROCAUC`, `PrecisionRecallCurve`, `ConfusionMatrix`, `ClassificationReport`) + `Brier Score` & *Reliability Diagram* + Tabel Perbandingan Akhir (Baseline vs MLP).
