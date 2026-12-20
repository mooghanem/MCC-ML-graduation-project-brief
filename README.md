# Hotel Bookings: Cancellation and Price Prediction

MCC Machine Learning Track, Week 8 Graduation Project.

Two supervised models built on one dataset, with an evaluation designed so that another person can check and trust the results.

| Task | Target | Type | Final model | Test score |
|---|---|---|---|---|
| 1 | `is_canceled` | Classification | HistGradientBoosting (tuned) | F1 = 0.698 |
| 2 | `adr` (average daily rate) | Regression | HistGradientBoosting (tuned) | MAE = 12.34 |

---

## 1. Repository contents

```
.
├── hotel_bookings_v2.csv            club dataset (117,576 rows x 27 columns)
├── hotel_bookings_project.ipynb     full analysis, runs top to bottom
├── presentation.pptx                five-minute slide deck
├── README.md
└── LICENSE                          MIT
```

The notebook looks for the dataset at `data/hotel_bookings_v2.csv` first and falls back to `hotel_bookings_v2.csv` in the same folder as the notebook, so it runs with either layout. Run it from the folder that contains the notebook.

**Environment:** Python 3.13, pandas 3.0, NumPy 2.5, scikit-learn 1.9, matplotlib, seaborn. Running the whole notebook takes about 12 minutes on two CPU cores. All randomness uses seed `42`, so results are reproducible.

---

## 2. Data

Hotel booking records from two hotels in Portugal (City Hotel and Resort Hotel). This is the modified club version of the Kaggle Hotel Booking Demand dataset; it is not the Kaggle file.

### Problems found and how they were handled

| # | Problem | Decision |
|---|---|---|
| 1 | Exact duplicate rows: 27,484 in the raw file, 31,551 after text labels were normalised (some duplicates differed only in letter case) | Removed before the split. There is no booking id, so rows identical in all columns are treated as repeated records. This also prevents identical rows from landing in both train and test |
| 2 | `customer_type` had 12 labels that are really 4 categories in different letter cases | Normalised to title case |
| 3 | `Undefined` in `meal` (1,131 rows), `market_segment` (2) and `distribution_channel` (5) | `meal` mapped to `SC` (the data dictionary treats them as the same); the other two labelled `Unknown` |
| 4 | Missing `agent` (15,447 rows), `country` (477) and `children` (4) | `agent` becomes the category `None`, `country` becomes `Unknown`, `children` is set to 0. Missing agent carries signal (25% cancelled versus 39%), so it is kept as its own category |
| 5 | 70 zero-night and 180 zero-guest bookings | Removed as invalid stays (166 rows remained after duplicates were removed) |
| 6 | `is_repeated_guest` contradicted the history columns (6,192 rows flagged 0 with previous bookings) | Flag set to 1 whenever previous bookings exist |
| 7 | `adr` has 1,001 negative values, 2,152 values at or below zero, and one extreme value of 5,400 (the next highest is 510) | Rows with `adr` at or below 0, or above 1000, are excluded from the regression task only, using the same rule on train and test |

After cleaning: **85,859 rows**, of which about **27.9% are cancelled**.

### Engineered features

Built from the same row only, so building them before the split cannot leak information: `total_nights`, `total_guests`, `has_kids`, `prior_bookings`, and the corrected `is_repeated_guest`.

---

## 3. Methodology

### 3.1 Split

One stratified 80/20 split on `is_canceled`, seed 42.

| Part | Rows |
|---|---|
| Train | 68,687 |
| Test | 17,172 |
| Regression train (valid `adr`) | 67,097 |
| Regression test (valid `adr`) | 16,779 |

Exploratory analysis, leakage checks, model selection and tuning all use the training set only. The test set is scored once per task, at the very end.

### 3.2 Leakage review

For each column the question was: would this value be known at the moment the booking is placed?

| Column | Evidence | Decision (classification) |
|---|---|---|
| `required_car_parking_spaces` | 0% cancelled when a space is recorded | Excluded |
| `assigned_room_type` | 5% cancelled when the room differs from the reserved one, 32% otherwise; the room is assigned at check-in | Excluded (`reserved_room_type` kept) |
| `booking_changes` | Counted up to check-in or cancellation | Excluded |
| `deposit_type` | Known at booking; non-refundable bookings are cancelled 96% of the time | Kept, tested in an ablation |
| `days_in_waiting_list` | Known at confirmation | Kept |
| `adr` | The other task's target, contains invalid values | Excluded |

For regression, `is_canceled` and `assigned_room_type` are excluded for the same timing reason.

**Ablation (3-fold CV ROC-AUC, default gradient boosting):**

| Variant | ROC-AUC | Change |
|---|---|---|
| Final feature set | 0.8852 | |
| + `required_car_parking_spaces` | 0.9001 | +0.0149 |
| + `assigned_room_type` | 0.8929 | +0.0077 |
| + `booking_changes` | 0.8888 | +0.0036 |
| - `deposit_type` | 0.8838 | -0.0014 |
| - `days_in_waiting_list` | 0.8849 | -0.0003 |

Adding the excluded columns raises the score with information that does not exist at prediction time. Removing `deposit_type` costs almost nothing, so the results do not depend on it.

### 3.3 Preprocessing

Everything that learns from data sits inside a scikit-learn `Pipeline`, so each cross-validation fold fits it on its own training rows only.

- Numeric columns are scaled only for logistic and linear regression. Tree models get raw values.
- Categorical columns are one-hot encoded. Categories seen in under 1% of the fitting rows are grouped into one bucket, which handles the high-cardinality `country` and `agent` columns and unseen categories.

### 3.4 Metrics and why

**Classification** (about 28% cancelled, so the classes are imbalanced):

| Metric | Role | Reason |
|---|---|---|
| F1 (cancelled class) | Primary: compare, tune, select | Balances missed cancellations (lost revenue) against false alarms (overbooking) |
| ROC-AUC | Secondary | Threshold-independent ranking quality |
| Precision, recall, accuracy | Reported | Explain the F1 trade-off. Accuracy alone is misleading: always predicting "kept" already scores about 72% |

**Regression:**

| Metric | Role | Reason |
|---|---|---|
| MAE | Primary: compare, tune, select | Error in currency per night, easy to explain, robust to the long upper tail |
| RMSE | Secondary | Penalises large misses more |
| R² | Reported | Share of price variation explained, compared with the mean baseline |

### 3.5 Cross-validation, tuning and selection

- Classification uses stratified 5-fold CV; regression uses shuffled 5-fold CV. Every model uses the same folds.
- The improvement step is a randomised search (10 candidates, 3-fold CV) on gradient boosting, scored on the primary metric. The tuned model is then re-scored on the same 5 folds as every other model.
- The final model is the one with the best validation score. Training scores and the test set play no role in selection.
- **Classification threshold:** the F1-optimal cut-off (0.344) is chosen from out-of-fold training predictions. Out-of-fold F1 improves from 0.665 at the default 0.5 to 0.692.

---

## 4. Results

### 4.1 Classification (`is_canceled`)

5-fold cross-validation on the training set:

| Model | Val F1 | Train F1 | Val ROC-AUC |
|---|---|---|---|
| Dummy (majority) | 0.000 | 0.000 | 0.500 |
| Logistic Regression (baseline) | 0.537 | 0.539 | 0.826 |
| Decision Tree | 0.638 | 0.656 | 0.867 |
| Random Forest | 0.656 | 0.767 | 0.888 |
| HistGradientBoosting | 0.658 | 0.674 | 0.886 |
| **HistGradientBoosting (tuned)** | **0.665** | 0.698 | 0.888 |

Tuned parameters: learning rate 0.1, 400 iterations, 31 leaves, minimum 100 samples per leaf, L2 regularisation 10.

### 4.2 Regression (`adr`)

5-fold cross-validation on the training set:

| Model | Val MAE | Train MAE | Val R² |
|---|---|---|---|
| Dummy (mean) | 38.64 | 38.63 | 0.000 |
| Linear Regression (baseline) | 22.09 | 22.06 | 0.634 |
| Decision Tree | 16.34 | 15.03 | 0.770 |
| Random Forest | 12.23 | 7.54 | 0.848 |
| HistGradientBoosting | 14.01 | 13.59 | 0.833 |
| **HistGradientBoosting (tuned)** | **12.21** | 10.71 | 0.847 |

Tuned parameters: absolute-error loss, learning rate 0.1, 600 iterations, 63 leaves, minimum 100 samples per leaf, L2 regularisation 1.

### 4.3 Final test-set results (scored once)

| Target | Final model | Primary metric | Test | Other test metrics |
|---|---|---|---|---|
| `is_canceled` | HistGradientBoosting (tuned) | F1 | **0.698** | ROC-AUC 0.889, accuracy 0.815, precision 0.641, recall 0.765 |
| `adr` | HistGradientBoosting (tuned) | MAE | **12.34** | RMSE 19.73, R² 0.850 |

Test scores agree with validation scores: classification F1 is 0.698 on test versus 0.692 out-of-fold at the same threshold, ROC-AUC is 0.889 versus 0.888, regression MAE is 12.34 versus 12.21, and R² is 0.850 versus 0.847. This agreement supports the validity of the validation procedure.

### 4.4 Overfitting and underfitting

| Model | Behaviour | Evidence |
|---|---|---|
| Logistic / linear regression | Underfits | Low scores on both train and validation, near-zero gap |
| Random forest | Overfits | Largest train-validation gaps: F1 0.111 and MAE 4.69 |
| Tuned gradient boosting | Well balanced | F1 gap 0.033, MAE gap 1.51, with the best validation scores |

Learning curves for both final models show the validation score still improving slowly as training size grows, with train and validation moving closer together. More data would help a little; there is no sign of a serious bias or variance problem.

---

## 5. Limitations

- There is no booking or guest id, so near-identical bookings (for example group reservations, about 8.7% of training rows share an identical feature vector) can fall into different folds. Cross-validation scores may be slightly optimistic.
- The split is random, not chronological. A production system would train on past bookings and predict future ones, so a time-based check is the natural next step.
- `deposit_type` is an unusually strong signal on its own. The ablation shows the model loses very little without it, but if it is an artefact of how the data was recorded it deserves a question to the data owner.
- The regression model predicts prices for stays with a valid nightly rate only; zero-rate and negative-rate bookings were excluded.

---

## 6. Notebook structure

1. Data understanding and cleaning
2. Train / test split
3. Exploratory analysis (training set only)
4. Leakage review and ablation
5. Preprocessing pipeline
6. Task 1: classification (metrics, baselines, CV, tuning, threshold, over/underfitting checks, test evaluation)
7. Task 2: regression (same structure)
8. Summary of final models
9. Problem log
10. Limitations
11. Code walkthrough

---

## 7. Code overview

| Component | Purpose |
|---|---|
| `clean(frame)` | Strips whitespace, normalises `customer_type`, replaces `Undefined` labels, fills missing `country`, `children` and `agent`; followed by duplicate and invalid-stay removal |
| `make_prep`, `clf_pipe`, `reg_pipe` | Build the `ColumnTransformer` (scaling plus one-hot with rare-category grouping) and wrap it with a model in one `Pipeline` |
| `cv_summary` | Runs `cross_validate` with train scores for each model; returns mean validation score, fold standard deviation and mean training score |
| `RandomizedSearchCV` | Tunes gradient boosting on the primary metric, with early stopping inside the model |
| `cross_val_predict` + `precision_recall_curve` | Produce out-of-fold probabilities and select the F1-optimal threshold |
| `plot_lc` | Learning curve: refits on growing fractions of the training data and plots train and validation scores |

---

## 8. Reproducing the results

1. Keep `hotel_bookings_v2.csv` next to the notebook (or inside a `data/` folder).
2. Open `hotel_bookings_project.ipynb` and run all cells from top to bottom.
3. The summary table in section 8 of the notebook reproduces the final results above.
