# Problem Definition: Hotel Booking Cancellation Prediction (ANN)

## 1. Executive Summary & Problem Framing

### 1.1 Business & Engineering Objective
Hotel inventory is perishable: an unsold room tonight is permanently lost revenue. With online booking cancellation rates averaging 35%–40% across the industry, hotels face severe *ghost demand*, inefficient pricing, and costly overbooking errors.

**Engineering Goal:** Build a binary classification model using an **Artificial Neural Network (ANN)** on `hotel_bookings.csv` (`119,390` records, `32` columns) to predict the probability that a reservation will be canceled (`is_canceled = 1`) based strictly on information available **prior to check-in**.

### 1.2 Target & Evaluation Framing
- **Target Variable:** `is_canceled` (`0` = Not Canceled, `1` = Canceled).
- **Why Accuracy Alone Is Insufficient:** Misclassification costs are asymmetric.
  - **False Negative** (predicting *not canceled*, but guest cancels) $\rightarrow$ Empty room / lost revenue.
  - **False Positive** (predicting *canceled*, hotel overbooks, but guest shows up) $\rightarrow$ Guest relocation (*walk-relocation*), compensation cost, and brand damage.
- **Primary Metrics:** **ROC-AUC** (ranking quality across thresholds), **PR-AUC** (performance on the positive/canceled class), **F1-Score**, and **Brier Score / Calibration** (critical if predicted probabilities will drive dynamic overbooking).

---

## 2. Exploratory Data Analysis (EDA) Strategy

EDA is not an open-ended plotting exercise. Every question below is designed to directly inform **data cleaning, feature engineering, train/test splitting, or ANN architecture decisions**.

### 2.1 Hypothesis-Driven Analytical Questions

| # | Analytical Question | Engineering & Domain Argument (Why We Must Ask This) | Downstream Decision Impact |
| :--- | :--- | :--- | :--- |
| **Q1** | **What is the exact class balance of `is_canceled` overall and per hotel type (`City Hotel` vs `Resort Hotel`)?** | Severe class imbalance biases gradient updates toward the majority class, causing an ANN to output poorly calibrated probabilities. Furthermore, City and Resort hotels serve different segments (business vs. leisure) and often exhibit distinct baseline cancellation rates. | Determines whether to use weighted BCE loss (`pos_weight`), stratified splitting, or segment-aware evaluation. |
| **Q2** | **How do booking volume and cancellation rate behave across time (`arrival_date_year`, `arrival_date_month`, `arrival_date_week_number`)?** | Real-world booking data is temporal. If cancellation behavior shifts across 2015–2017 (*concept drift*), a random train/test split will leak future trends and overestimate production performance. | Decides between **temporal split** vs. stratified random split, and validates whether cyclical encoding ($\sin/\cos$) is needed for month/week features. |
| **Q3** | **How strongly does `lead_time` correlate with cancellation, and is the relationship linear or non-linear?** | Longer lead times increase uncertainty (plans change, guests find cheaper alternatives). Checking whether risk plateaus or spikes at specific thresholds reveals whether raw scaling suffices or log-transformation / binning helps the ANN converge faster. | Guides numerical transformation (`log1p` + `RobustScaler`/`StandardScaler`). |
| **Q4** | **Why does `deposit_type` interact paradoxically with `market_segment` and `distribution_channel`?** | Intuitively, `Non Refund` deposits should *lower* cancellations, yet in hotel datasets they frequently show near-100% cancellation due to bulk group bookings via OTAs/TA. Failing to investigate this interaction risks misinterpreting model behavior and missing critical feature interactions. | Confirms need for non-linear capacity in the ANN and/or explicit interaction features (`market_segment` $\times$ `deposit_type`). |
| **Q5** | **Do commitment signals (`total_of_special_requests`, `required_car_parking_spaces`, `booking_changes`) reliably separate canceled vs. non-canceled bookings?** | Guests who request parking or special amenities demonstrate high intent to arrive. Quantifying this separation establishes a sanity benchmark for feature importance and confirms signal strength before training. | Validates high-signal features and informs binary flag engineering (e.g., `has_special_request`, `needs_parking`). |
| **Q6** | **How predictive is guest history (`is_repeated_guest`, `previous_cancellations`, `previous_bookings_not_canceled`)?** | Past behavior is often the strongest predictor of future reliability. However, raw counts can be skewed by a few corporate/group accounts. | Determines whether to engineer a normalized ratio feature: `prev_cancel_ratio = prev_cancel / (prev_cancel + prev_not_cancel + 1)`. |
| **Q7** | **Is the discrepancy between `reserved_room_type` and `assigned_room_type` a valid pre-arrival feature or an operational leakage trap?** | Room reassignment (`reserved != assigned`) often shows a very low cancellation rate. If reassignment happens *at check-in* (i.e., only for guests who actually arrive), using it constitutes **target leakage**. | Determines whether `assigned_room_type` must be dropped or kept based on operational assumptions. |
| **Q8** | **How do pricing (`adr`) and stay structure (`stays_in_weekend_nights`, `stays_in_week_nights`, `adults`, `children`, `babies`) affect cancellation risk?** | High `adr` combined with long stays magnifies financial exposure and price-shopping behavior. Understanding these distributions uncovers anomalies and informs composite features (`total_stay`, `total_guests`, `total_booking_value`). | Drives domain feature engineering and outlier clipping thresholds. |

---

### 2.2 Data Quality Audit Checklist

Before any preprocessing or modeling, the following **6 Data Quality Audits** must be executed and documented.

#### 1. Target & Operational Leakage Audit
- **Columns to inspect:** `reservation_status`, `reservation_status_date`, `assigned_room_type`.
- **Argument:** `reservation_status` (`Canceled`, `Check-Out`, `No-Show`) is a 1-to-1 proxy of `is_canceled`, and `reservation_status_date` is recorded when the final outcome occurs. Keeping them allows the ANN to memorize the label (~99%+ offline accuracy) while being completely unusable at booking time. `assigned_room_type` must be audited for post-arrival leakage risk.

#### 2. Missing Value Semantics & Hidden Nulls Audit
- **Columns to inspect:** `company` (~94% null), `agent` (~13.7% null), `country` (488 nulls), `children` (4 nulls), plus string placeholders like `"NULL"`, `"Undefined"`, or `"SC"` in `meal`, `market_segment`, and `distribution_channel`.
- **Argument:** In this dataset, missing values in `agent` and `company` are **MNAR (Missing Not At Random)**—they indicate direct/individual bookings rather than missing sensor data. Dropping null rows would discard >94% of the dataset; blind imputation without preserving missingness destroys business signal. They must be converted into explicit categories (`"None"`/`0`) and/or binary flags (`has_agent`, `is_company_booking`).

#### 3. Domain & Logical Anomaly Audit
- **Checks to confirm:**
  - Zero-guest bookings: `adults + children + babies == 0`.
  - Zero-night stays: `stays_in_weekend_nights + stays_in_week_nights == 0`.
  - Invalid/extreme pricing: `adr < 0`, `adr == 0`, and extreme outliers (e.g., `adr > 1000`).
- **Argument:** Neural networks optimize via gradient descent over continuous activations. A single corrupted outlier (e.g., `adr = 5400`) severely skews `StandardScaler` statistics, destabilizes gradients, and degrades weight updates across the entire batch. Zero-guest rows represent system/accounting artifacts, not real reservations.

#### 4. Duplicate & Near-Duplicate Record Audit
- **Checks to confirm:** Count exact duplicate rows (`df.duplicated().sum()`) and inspect whether they stem from legitimate group bookings or logging duplication.
- **Argument:** Identical rows split across training and validation sets create **train-test contamination**, inflating validation metrics without improving generalization on unseen guests. We must quantify duplicate prevalence and evaluate model performance both with and without deduplication.

#### 5. Categorical Cardinality & Rare-Level Audit
- **Columns to inspect:** `country`, `agent`, `company`, `reserved_room_type`, `assigned_room_type`.
- **Argument:** High-cardinality categoricals (`country` has 170+ unique codes; `agent` has 300+ IDs) cause dimensionality explosion under One-Hot Encoding, drastically increasing ANN parameter count and overfitting risk. Auditing the frequency tail determines the exact strategy: **Top-K + `"Other"` bucketing**, **Frequency Encoding**, or **Entity Embeddings**.

#### 6. Numerical Skewness, Scale Disparity & Multicollinearity Audit
- **Columns to inspect:** `lead_time`, `adr`, `days_in_waiting_list`, `previous_cancellations`, `booking_changes`, `arrival_date_*`.
- **Argument:** Features span vastly different scales (`adr` in hundreds, `lead_time` up to 700+, binary flags in `{0, 1}`) and exhibit heavy right skew. Unscaled or heavily skewed inputs cause slow/unstable convergence in ANNs and saturate activation functions. Auditing skewness and collinearity guides exact scaling (`PowerTransformer` / `log1p` + `RobustScaler`) and redundant feature pruning.

---

## 3. Visualization Plan

Each visualization below is mapped to a specific analytical objective and engineering decision. No chart should be generated without a clear decision it informs.

### 3.1 Summary Matrix

| Group | Chart Type | Target Columns / Features | Information Revealed | Engineering Decision Unlocked |
| :--- | :--- | :--- | :--- | :--- |
| **A. Target & Balance** | Grouped Bar Chart (Counts + %) | `is_canceled` grouped by `hotel` | Baseline class balance overall and across City vs. Resort hotels. | Loss weighting, stratification, and baseline accuracy threshold. |
| **B. Numerical Distributions & Outliers** | Histogram + KDE & Boxplot (split by `is_canceled`) | `lead_time`, `adr`, `days_in_waiting_list`, `total_stay` | Distribution shape, skewness, tail outliers, and class separability. | Outlier clipping bounds, `log1p` transform, and scaler choice (`StandardScaler` vs `RobustScaler`). |
| **C. Categorical Risk Profiles** | Dual Panel: Volume Bar + Cancellation Rate Point/Bar Plot | `deposit_type`, `market_segment`, `distribution_channel`, `customer_type`, `meal` | Which categories drive the highest cancellation risk *and* whether they have enough volume to matter. | Rare-category grouping and business-risk prioritization. |
| **C. Interaction Diagnostics** | 2D Annotated Heatmap (Cancellation Rate & Count) | `market_segment` $\times$ `deposit_type`; `hotel` $\times$ `customer_type` | Exposes hidden interaction effects (e.g., `Groups` + `Non Refund` anomaly). | Justifies interaction features and validates non-linear ANN modeling. |
| **D. Temporal & Seasonality** | Dual-Axis Line Chart (Volume vs. Cancellation Rate) | `arrival_date_month` (ordered Jan–Dec) & `arrival_date_year` | Monthly seasonality peaks and year-over-year drift (2015–2017). | Cyclical encoding ($\sin/\cos$) and temporal vs. random split strategy. |
| **E. Commitment & Loyalty Signals** | Cancellation Rate Bar Plot with Error Bars / Volume Labels | `total_of_special_requests`, `required_car_parking_spaces`, `booking_changes`, `is_repeated_guest`, `room_type_changed` | Monotonicity and strength of behavioral intent signals. | Confirms feature engineering hypotheses and flags leakage risk on `room_type_changed`. |
| **F. Multicollinearity & Associations** | Correlation Heatmap (Pearson/Spearman) + Cramér's V Matrix | All numerical features; all categorical features | Redundant features (e.g., `arrival_date_week_number` vs `arrival_date_month`) and strongest linear/monotonic drivers. | Feature pruning to reduce input noise and stabilize ANN weights. |
| **G. Data Quality & Cardinality** | Missingness Bar Chart + Top-20 Cumulative Frequency (Pareto) Chart | All columns with nulls; `country`, `agent`, `company` | Exact missingness proportion and cumulative coverage of Top-K categories (e.g., do Top 15 countries cover 90% of bookings?). | Exact cutoff $K$ for Top-K bucketing vs. Entity Embedding design. |

---

## 4. Execution Roadmap

To move systematically from problem definition to a production-grade ANN:

1. **Phase 1 — Data Quality Audit (`eda/eda1.ipynb`)**
   - Execute all 6 Data Quality Audits quantitatively (missingness, duplicates, zero-guest/zero-night anomalies, `adr` outliers, leakage columns).
2. **Phase 2 — Hypothesis-Driven EDA & Visualizations (`eda/eda1.ipynb`)**
   - Generate the planned charts (Groups A–G) and document concrete answers to Q1–Q8 in `analysis/analysis.md`.
3. **Phase 3 — Leak-Free Preprocessing & Feature Engineering Pipeline**
   - Drop leakage columns, clean verified anomalies, engineer domain features (`total_stay`, `total_guests`, `prev_cancel_ratio`, cyclical date encodings, missingness flags), and fit all encoders/scalers **strictly on the training split**.
4. **Phase 4 — Baseline & ANN Modeling (`train/train1.ipynb`)**
   - Establish a fast baseline (e.g., Logistic Regression / LightGBM) for benchmarking, then build, regularize (Dropout, BatchNorm, EarlyStopping), tune, and calibrate the ANN architecture.
