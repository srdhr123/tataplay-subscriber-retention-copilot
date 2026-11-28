# Tata Play Subscriber Retention & Support Copilot

## 1. Overview

This project builds a Tata Play Subscriber Retention & Support Copilot using subscriber, recharge, plan, and customer support ticket data.

The project aims to:
- Prepare and analyze subscriber and recharge data.
- Predict subscriber churn using machine learning.
- Segment subscribers and identify retention priorities.
- Classify support tickets and extract relevant information.
- Use policy documents and a mock LLM to support customer service workflows.

The project is organized into four parts:

- **Part A:** Data Foundation — Audit, Clean, Store, Query
- **Part B:** Churn Prediction
- **Part C:** Subscriber Segmentation and Retention Prioritization
- **Part D:** Support Copilot

## 2. Reproduce

The following commands reproduce the project from the repository root using Windows PowerShell.

### Step 1: Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Step 2: Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 3: Generate the project data

```powershell
python generate_data.py
```

### Step 4: Run Part A scripts

```powershell
python src/task1_data_audit.py
python src/task2_clean_subscribers.py
python src/task3_clean_recharges.py
python src/task4_create_database.py
python src/check_database.py
python src/task5_run_queries.py
```

**Note:** The reproduction commands for Parts B, C and D will be added after those parts are implemented and tested.

## 3. Part A — Data Foundation: Audit, Clean, Store, Query

### 3.1 Raw Data Audit

The raw data audit was performed using pandas.

**Subscribers.csv**

- Rows: 2,415
- Exact duplicate rows: 15
- Distinct subscriber IDs: 2,400
- Blank age values: 99
- Invalid age values outside 10–100: 6
- Blank payment modes: 116
- Distinct raw city spellings: 22
- Distinct raw auto_renew spellings: 6
- Blank next_cycle_recharge_inr values: 516

**Recharges.csv**

- Rows: 13,055
- Exact duplicate rows: 60
- Distinct recharge IDs: 12,995
- Non-numeric amount values: 366
- Distinct raw status spellings: 6
- Records with unknown subscriber IDs: 10

### 3.2 Subscriber Data Cleaning

The following cleaning operations were performed:

1. Removed 15 exact duplicate rows. Final records: 2,400.
2. Standardized city names by trimming spaces, ignoring case and mapping alternate spellings.
3. Standardized cities to Bengaluru, Chennai, Delhi, Hyderabad, Kolkata, Mumbai and Pune.
4. Converted auto_renew values into Yes and No.
5. Converted age values to numeric format.
6. Changed ages outside the 10–100 range to missing values.
7. Preserved missing values instead of filling them.

**Final city distribution**

| City | Subscribers |
|---|---:|
| Mumbai | 524 |
| Delhi | 436 |
| Chennai | 391 |
| Bengaluru | 386 |
| Hyderabad | 262 |
| Pune | 245 |
| Kolkata | 156 |

**Auto-renew distribution**

| Value | Count |
|---|---:|
| No | 1,355 |
| Yes | 1,045 |

Additional results:

- Final subscribers: 2,400
- Missing ages: 104
- Missing payment modes: 114
- Churned subscribers: 514
- Churn percentage: 21.42%

### 3.3 Recharge Data Cleaning

The following operations were performed:

1. Removed 60 exact duplicate rows.
2. Removed 10 records whose subscriber IDs did not exist in the cleaned subscriber table.
3. Converted recharge status values to lowercase.
4. Converted amount_inr values to numeric format.
5. Rebuilt 364 amounts that could not be converted, using the subscriber's monthly_recharge_inr.
6. Converted recharge_date into a date format.
7. Saved the cleaned recharge data.

**Final recharge results**

- Original records: 13,055
- Duplicate records removed: 60
- Unknown subscriber records removed: 10
- Final records: 12,985
- Amounts rebuilt: 364
- Remaining non-numeric amounts: 0

**Recharge status distribution**

| Status | Count |
|---|---:|
| success | 11,442 |
| failed | 1,422 |
| pending | 121 |

Total successful recharge amount: **INR 6,457,573**

### 3.4 Plans Data

The original plans.csv file was copied unchanged into:

`data/clean/plans.csv`

The plans table contains 6 rows and 5 columns.

### 3.5 Missing Value Handling

No missing values were filled during Part A.

Missing values were preserved because imputation belongs inside the Part B machine learning pipeline, after the train-test split. This prevents information from the test data from influencing the imputation process.

### 3.6 SQLite Database

The three cleaned tables were stored in:

`data/tataplay.db`

Database tables:

- subscribers
- recharges
- plans

The database was created using Python's sqlite3 library and pandas `DataFrame.to_sql()`.

### 3.7 SQL Query Results

All queries use successful recharges unless otherwise specified.

#### Q1 — Revenue by Plan

The query uses INNER JOIN between recharges, subscribers and plans.

| Plan | Total Revenue (INR) | Average Recharge (INR) | Unique Subscribers |
|---|---:|---:|---:|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

The Premium revenue result was independently verified using pandas groupby.

#### Q2 — Subscribers Who Never Successfully Recharged

- Total subscribers: 76
- Subscribers with tenure_months = 0: 68

An INNER JOIN would return only subscribers who have matching successful recharge records. Therefore, it would exclude subscribers without successful recharges and hide the 76 subscribers identified by this query.

#### Q3 — Ranking Within a City

Number of subscribers with RANK() = 1:

| City | Rank 1 Count |
|---|---:|
| Bengaluru | 10 |
| Chennai | 10 |
| Delhi | 5 |
| Hyderabad | 5 |
| Kolkata | 2 |
| Mumbai | 6 |
| Pune | 4 |

Kolkata's first four rows:

| Subscriber ID | Total | RANK | DENSE_RANK | ROW_NUMBER |
|---|---:|---:|---:|---:|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

ROW_NUMBER() = 1 returns exactly one subscriber per city.

For selecting exactly one top spender per city, ROW_NUMBER() is appropriate because it assigns a unique row number using subscriber_id to break ties. RANK() and DENSE_RANK() can return multiple top-ranked subscribers when amounts are tied.

#### Q4 — Running Total

Subscriber ID: TP00010

| Recharge | Amount (INR) | Running Total (INR) |
|---|---:|---:|
| R000053 | 498 | 498 |
| R000055 | 498 | 996 |
| R000056 | 498 | 1,494 |
| R000057 | 498 | 1,992 |
| R000058 | 498 | 2,490 |

Total successful recharge records: 5

Final running total: **INR 2,490**

### 3.8 Part A Conclusion

Part A completed the data foundation for the Tata Play Subscriber Retention & Support Copilot.

The raw data was audited, cleaned, stored in SQLite and queried using four SQL analyses. All four SQL query results matched the reference values provided in the capstone instructions.

## 4. Part B — Churn Prediction

**Status:** Completed.

Part B developed and evaluated machine learning models to predict subscriber churn for April 2026 using subscriber and recharge data.

### 4.1 Problem Framing

The objective is to identify subscribers who are likely to churn so that the retention team can take preventive action.

- **Decision:** Identify subscribers at risk of churn.
- **Actor:** Retention team.
- **Action:** Prioritize subscribers for retention offers and follow-up.
- **Target variable:** `churned`
- **Target type:** Binary classification (0 = not churned, 1 = churned).

The business costs used for evaluation were:

| Error | Cost |
|---|---:|
| False Negative (missed churner) | INR 1,200 |
| False Positive (unnecessary retention offer) | INR 300 |

### 4.2 Modelling Dataset and Features

The modelling dataset was created by combining cleaned subscriber data with recharge behaviour features.

The observation window ended on **31 March 2026**, and the target represents churn during April 2026.

Recharge features calculated from the six-month observation window:

- `n_success_6m`: Number of successful recharges.
- `n_failed_6m`: Number of failed recharges.
- `recency_days`: Days since the last successful recharge.

Subscribers without recharge records were assigned zero for the recharge counts. Recency remained missing when no successful recharge existed.

The final modelling table contains:

- Subscribers: 2,400
- Numeric features: 12
- Categorical features: 4
- Total model features: 16

The target distribution was:

| Churn | Subscribers | Percentage |
|---|---:|---:|
| 0 — Not churned | 1,886 | 78.58% |
| 1 — Churned | 514 | 21.42% |

### 4.3 Train, Validation and Test Split

The data was split using stratified sampling and `random_state=42`.

| Dataset | Rows | Purpose |
|---|---:|---|
| Training | 1,440 | Model training and tuning |
| Validation | 480 | Model comparison and threshold selection |
| Test | 480 | Final evaluation |
| **Total** | **2,400** | |

Stratification maintained a similar churn percentage across all three datasets.

### 4.4 Data Preprocessing

A scikit-learn preprocessing pipeline was created using `ColumnTransformer`.

**Numeric features:**
- Missing values were filled using median imputation.
- Features were standardized using `StandardScaler`.

**Categorical features:**
- Missing values were filled using the most frequent value.
- Categories were encoded using `OneHotEncoder(handle_unknown="ignore")`.

The preprocessing steps were fitted using training data only and then applied to validation and test data.

After preprocessing, the dataset contained 31 transformed features.

### 4.5 Baseline Model Comparison

The following models were evaluated:

| Model | Training Accuracy | Validation F1 |
|---|---:|---:|
| Majority Class Baseline | — | 0.000 |
| Logistic Regression | — | 0.560 |
| Decision Tree | 1.000 | 0.459 |
| Random Forest | 1.000 | 0.514 |
The decision tree and random forest achieved perfect training accuracy, indicating possible overfitting.

### 4.6 Decision Tree Depth Experiment

Decision tree performance was evaluated at maximum depths from 1 to 10.

The best validation F1-score was obtained at depth 6:

- Best maximum depth: 6
- Validation F1-score: 0.545

Training accuracy increased as tree depth increased, while validation performance declined after depth 6. This indicates overfitting at higher tree depths.

Results were saved in `outputs/tree_depth_results.csv`.

### 4.7 Hyperparameter Tuning

Stratified 5-fold cross-validation was used with F1-score as the scoring metric.

**Logistic Regression**

- Parameter: `C`
- Values tested: 0.01, 0.1, 1, 10, 100
- Combinations: 5
- Total fits: 25
- Best C: 100
- Best mean CV F1-score: 0.507
- CV standard deviation: 0.035

**Random Forest**

Parameters tested:

- `n_estimators`: 50, 100, 150
- `max_depth`: 3, 4, 5, 6, 8
- `max_features`: 3, 4, 5

Results:

- Combinations: 45
- Total fits: 225
- Best parameters:
  - `n_estimators`: 100
  - `max_depth`: 8
  - `max_features`: 5
- Best mean CV F1-score: 0.439
- CV standard deviation: 0.061

### 4.8 Data Leakage Experiment

Two Logistic Regression experiments were conducted to understand the effect of data leakage.

The following columns were excluded from the final model because they contain information that would not be available at prediction time:

- `closure_request_logged`
- `next_cycle_recharge_inr`

| Experiment | Accuracy | F1-score |
|---|---:|---:|
| With leakage columns | 0.9833 | 0.9612 |
| Without leakage columns | 0.8229 | 0.5143 |

The experiment shows that leakage columns artificially improve model performance. They were therefore excluded from the final feature set.

### 4.9 Threshold Selection and Business Cost

The classification threshold was selected using validation data by comparing business costs across thresholds from 0.10 to 0.90.

| Model | Selected Threshold | Validation Cost |
|---|---:|---:|
| Logistic Regression | 0.20 | INR 56,400 |
| Random Forest | 0.30 | INR 53,100 |

Random Forest was selected because it achieved the lower validation cost and a higher validation F1-score.

The test set was not used for threshold selection.

### 4.10 Final Test Evaluation

The selected Random Forest pipeline was evaluated once on the held-out test dataset using a threshold of 0.30.

**Confusion Matrix**

| | Predicted: Not Churned | Predicted: Churned |
|---|---:|---:|
| Actual: Not Churned | 310 | 67 |
| Actual: Churned | 29 | 74 |

**Final test metrics**

| Metric | Result |
|---|---:|
| True Negatives | 310 |
| False Positives | 67 |
| False Negatives | 29 |
| True Positives | 74 |
| Precision | 0.525 |
| Recall | 0.718 |
| F1-score | 0.607 |
| Total Business Cost | INR 54,900 |

**Business cost comparison**

| Policy | Test Cost |
|---|---:|
| No action | INR 123,600 |
| Offer everyone | INR 113,100 |
| Selected Random Forest | INR 54,900 |

The selected model reduced the estimated cost by INR 68,700 compared with taking no action.

The model passed the required acceptance criteria:

- Test cost below INR 74,160.
- Recall at least 0.55.
- F1-score at least 0.50.

### 4.11 Feature Importance and Model Interpretation

**Random Forest feature importance**

The five most influential features were:

| Feature | Importance |
|---|---:|
| `support_calls_90d` | 0.1961 |
| `recency_days` | 0.0906 |
| `tenure_months` | 0.0818 |
| `n_success_6m` | 0.0786 |
| `hd_hours_per_week` | 0.0668 |

Support calls during the last 90 days were the most influential feature in the Random Forest model.

**Logistic Regression coefficients**

Important coefficient results included:

| Feature | Coefficient | Association |
|---|---:|---|
| `support_calls_90d` | +1.0747 | Higher churn |
| `tenure_months` | -0.5112 | Lower churn |
| `auto_renew_Yes` | -1.3237 | Lower churn |
| `auto_renew_No` | +0.2890 | Higher churn |

Positive coefficients are associated with higher predicted churn, while negative coefficients are associated with lower predicted churn. These are model associations, not proof of causation.

### 4.12 Saved Model and Outputs

The selected Random Forest pipeline was saved using joblib.

The saved model was reloaded and tested. Both probability and prediction outputs were identical after reloading.

Required output files:

- `outputs/churn_model.joblib`
- `outputs/test_scores.csv`

Additional analysis outputs:

- `outputs/tree_depth_results.csv`
- `outputs/logistic_tuning_results.csv`
- `outputs/random_forest_tuning_results.csv`
- `outputs/leakage_experiment_results.csv`
- `outputs/threshold_cost_results.csv`
- `outputs/random_forest_feature_importance.csv`
- `outputs/logistic_coefficients.csv`

The test score file contains 480 rows with subscriber ID, churn probability and actual churn label.

### 4.13 Part B Conclusion

Part B completed the churn prediction workflow, including feature engineering, preprocessing, model comparison, hyperparameter tuning, leakage testing, threshold selection and final test evaluation.

The selected Random Forest model achieved a test F1-score of 0.607, recall of 0.718 and estimated business cost of INR 54,900.

The results demonstrate how machine learning can help prioritize subscribers for retention activities using historical subscriber and recharge behaviour. The results are based on synthetic project data and should not be interpreted as actual Tata Play customer outcomes.

## 5. Part C — Subscriber Segmentation and Retention Prioritization

**Status:** Pending implementation.

This section will document subscriber segmentation, retention prioritization, methodology, and results after Part C is completed.

Expected output files:

- `outputs/segments.csv`
- `outputs/retention_priority.csv`

## 6. Part D — Support Copilot

**Status:** Pending implementation.

This section will document ticket classification, information extraction, retrieval evaluation, retention briefs, and the support copilot workflow after Part D is completed.

Expected output files:

- `outputs/ticket_classification.csv`
- `outputs/ticket_extractions.jsonl`
- `outputs/rag_eval.csv`
- `outputs/retention_briefs.jsonl`

### 7. Limitations and Next Steps

### Current Limitations

- Part A and Part B have been completed.
- Part C subscriber segmentation and retention prioritization are pending.
- Part D support copilot development and evaluation are pending.
- The project uses generated/mock data and a mock LLM client; results should not be treated as actual Tata Play customer or production system results.

### Next Steps

1. Complete Part C subscriber segmentation and retention prioritization.
2. Complete Part D support ticket classification, extraction, RAG evaluation, and retention briefs.
3. Update reproduction commands for all parts.
4. Verify all required deliverables before final GitHub submission.
