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

Run all commands from the project root using Windows PowerShell.

### Step 1: Create and activate the virtual environment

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

### Step 4: Run Part A — Data Foundation

```powershell
python src/task1_data_audit.py
python src/task2_clean_subscribers.py
python src/task3_clean_recharges.py
python src/task4_create_database.py
python src/check_database.py
python src/task5_run_queries.py
```

### Step 5: Run Part B — Churn Prediction

```powershell
python src/partb_recharge_features.py
python src/partb_prepare_data.py
python src/partb_split_data.py
python src/partb_preprocessing.py
python src/partb_baseline_models.py
python src/partb_tree_depth.py
python src/partb_model_tuning.py
python src/partb_leakage_experiment.py
python src/partb_threshold_selection.py
python src/partb_final_evaluation.py
python src/partb_feature_importance.py
python src/partb_logistic_coefficients.py
```

### Step 6: Run Part C — Segmentation and Retention Prioritization

```powershell
python src/partc_kmeans.py
python src/partc_segment_profiles.py
python src/partc_new_subscriber.py
python src/partc_correlation.py
python src/partc_spend_models.py
python src/partc_stability.py
python src/partc_revenue_at_risk.py
```

### Step 7: Run Part D — Support Copilot

```powershell
python -m src.test_llm_client
python -m src.partd_classification
python -m src.test_ticket_schema
python -m src.partd_extraction
python -m src.partd_rag
python -m src.copilot
```

The project uses the supplied offline mock LLM by default. Live API mode requires an appropriately configured API key.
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
| Column | Data Type | Missing Values | Missing % |
|---|---|---:|---:|
| subscriber_id | str | 0 | 0.00% |
| city | str | 0 | 0.00% |
| plan_id | str | 0 | 0.00% |
| tenure_months | int64 | 0 | 0.00% |
| age | float64 | 99 | 4.10% |
| payment_mode | str | 116 | 4.80% |
| auto_renew | str | 0 | 0.00% |
| add_on_count | int64 | 0 | 0.00% |
| monthly_recharge_inr | int64 | 0 | 0.00% |
| hours_watched_per_week | float64 | 0 | 0.00% |
| hd_hours_per_week | float64 | 0 | 0.00% |
| sports_hours_per_week | float64 | 0 | 0.00% |
| channels_watched | int64 | 0 | 0.00% |
| support_calls_90d | int64 | 0 | 0.00% |
| closure_request_logged | str | 0 | 0.00% |
| next_cycle_recharge_inr | float64 | 516 | 21.37% |
| churned | int64 | 0 | 0.00% |

### Recharges.csv – Missing Value Report

| Column | Data Type | Missing Values | Missing % |
|---|---|---:|---:|
| recharge_id | str | 0 | 0.00% |
| subscriber_id | str | 0 | 0.00% |
| recharge_date | str | 0 | 0.00% |
| amount_inr | str | 0 | 0.00% |
| status | str | 0 | 0.00% |
| channel | str | 0 | 0.00% |

### Recharges.csv – Data Quality Findings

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

| Column | Data Type | Missing Values | Missing % |
|---|---|---:|---:|
| subscriber_id | str | 0 | 0.00% |
| city | str | 0 | 0.00% |
| plan_id | str | 0 | 0.00% |
| tenure_months | int64 | 0 | 0.00% |
| age | float64 | 99 | 4.10% |
| payment_mode | str | 116 | 4.80% |
| auto_renew | str | 0 | 0.00% |
| add_on_count | int64 | 0 | 0.00% |
| monthly_recharge_inr | int64 | 0 | 0.00% |
| hours_watched_per_week | float64 | 0 | 0.00% |
| hd_hours_per_week | float64 | 0 | 0.00% |
| sports_hours_per_week | float64 | 0 | 0.00% |
| channels_watched | int64 | 0 | 0.00% |
| support_calls_90d | int64 | 0 | 0.00% |
| closure_request_logged | str | 0 | 0.00% |
| next_cycle_recharge_inr | float64 | 516 | 21.37% |
| churned | int64 | 0 | 0.00% |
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

Two Random Forest experiments were conducted using RandomForestClassifier(n_estimators=100, random_state=42) to understand the effect of data leakage.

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


## 5. Part C — Segments, Spend Model and Revenue at Risk

### 1. K-Means Clustering

Used three features: `tenure_months`, `hours_watched_per_week`, and `monthly_recharge_inr`. StandardScaler was applied before K-Means clustering.

| K | Inertia | Silhouette |
|---:|---:|---:|
| 2 | 3728.22 | 0.4199 |
| 3 | 2812.96 | 0.3464 |
| 4 | 2193.93 | 0.3400 |
| 5 | 1781.09 | 0.3434 |
| 6 | 1502.48 | 0.3440 |
| 7 | 1292.83 | 0.3638 |
| 8 | 1191.42 | 0.3355 |

Selected **K=4** based on the elbow trend, silhouette results, and business interpretability. K=2 has the highest silhouette score but creates overly broad groups. K=8 has lower inertia because increasing the number of clusters generally reduces within-cluster squared error; inertia alone does not determine the best K.

### 2. Segment Profiles and Business Actions

| Segment | Subscribers | Avg Tenure (months) | Avg Weekly Hours | Avg Recharge (₹) | Churn Rate | Recommended Action |
|---|---:|---:|---:|---:|---:|---|
| Budget Viewers (0) | 593 | 23.58 | 7.08 | 301.33 | 22.4% | Offer affordable plan options |
| Loyal Regulars (1) | 543 | 34.16 | 22.24 | 559.73 | 13.4% | Encourage auto-renewal and loyalty |
| Premium (2) | 480 | 34.20 | 33.64 | 942.32 | 10.6% | Offer premium packs and upgrades |
| At-Risk (3) | 784 | 6.32 | 14.85 | 513.51 | 32.8% | Prioritize retention calls and targeted offers |

Churn was used only to describe the clusters, not as an input to K-Means. Cluster IDs are arbitrary labels.

**New subscriber assignment:** For tenure=4 months, weekly viewing=15 hours, and monthly recharge=₹520, the standardized Euclidean distances were:

| Cluster | Distance |
|---:|---:|
| 0 | 1.7083 |
| 1 | 2.0937 |
| 2 | 3.1170 |
| 3 | 0.1529 |

The nearest cluster is **At-Risk (Cluster 3)**. The manual distance calculation agrees with `KMeans.predict()`.

### 3. Correlation and Multicollinearity

Correlation analysis identified these feature pairs with absolute correlation greater than 0.9:

| Feature Pair | Correlation |
|---|---:|
| hours_watched_per_week – hd_hours_per_week | 0.979 |
| hours_watched_per_week – sports_hours_per_week | 0.947 |
| hours_watched_per_week – channels_watched | 0.938 |
| hd_hours_per_week – sports_hours_per_week | 0.927 |
| hd_hours_per_week – channels_watched | 0.921 |

The correlation between sports_hours_per_week and channels_watched was 0.891, below the 0.9 threshold.

### 4. Next-Cycle Recharge Prediction

Used only active subscribers (`churned=0`) and seven features:

- monthly_recharge_inr
- tenure_months
- hours_watched_per_week
- hd_hours_per_week
- sports_hours_per_week
- channels_watched
- support_calls_90d

The train/test split was 80/20 with `random_state=42`: 1,508 training rows and 378 test rows. StandardScaler was used in each model pipeline. Ridge and Lasso alpha values were selected using 5-fold GridSearchCV with R² scoring.

| Model | Best Alpha | CV R² | Test R² | MAE | RMSE |
|---|---:|---:|---:|---:|---:|
| Linear Regression | — | — | 0.99300 | 20.16 | 24.70 |
| Ridge | 0.01 | 0.99411 | 0.99300 | 20.16 | 24.70 |
| Lasso | 0.1 | 0.99412 | 0.99303 | 20.11 | 24.65 |

Lasso reduced the coefficients of `tenure_months`, `hours_watched_per_week`, and `channels_watched` to zero. These features overlap strongly with other viewing and engagement features. Lasso can retain some correlated features while removing redundant ones; a zero coefficient does not necessarily mean a feature has no business value.

### 5. Coefficient Stability Experiment

Five 80% subsamples of the training data were used to compare the standardized `hours_watched_per_week` coefficient.

| Model | Population Standard Deviation |
|---|---:|
| Linear Regression | 1.9451 |
| Ridge (alpha=30) | 0.8955 |

Ridge reduced coefficient variation by approximately 54%. This demonstrates improved coefficient stability under multicollinearity.

### 6. Revenue at Risk and Retention Priority

The best Ridge model (alpha=0.01) predicted next-cycle recharge for all 480 Part B test subscribers. Revenue at risk was calculated as:

`revenue_at_risk_inr = churn_probability × predicted_next_recharge_inr`

The top 15 subscribers were selected by descending revenue at risk.

- Total revenue at risk for the top 15: **₹8,716.53**
- Churned subscribers among the top 15: **12 out of 15**
- Output: `outputs/retention_priority.csv`

The priority list is based on test-set subscribers whose churn outcomes are already known. It demonstrates the prioritization method and is not a forward-looking evaluation.

### Part C Outputs

- `outputs/kmeans_results.csv` — inertia and silhouette scores for K=2 to K=8.
- `outputs/segments.csv` — segment assignments for all 2,400 subscribers.
- `outputs/retention_priority.csv` — top 15 retention priorities.
- `src/partc_kmeans.py`
- `src/partc_segment_profiles.py`
- `src/partc_new_subscriber.py`
- `src/partc_correlation.py`
- `src/partc_spend_models.py`
- `src/partc_stability.py`
- `src/partc_revenue_at_risk.py`

### Reproduce Part C

Run these commands from the project root with the virtual environment activated:

```powershell
python src/partc_kmeans.py
python src/partc_segment_profiles.py
python src/partc_new_subscriber.py
python src/partc_correlation.py
python src/partc_spend_models.py
python src/partc_stability.py
python src/partc_revenue_at_risk.py
```



## 6. Part D — Support Copilot

### Task 1 — Reliable LLM Client (6 marks)

Implemented `src/llm_client.py` with a configurable chat API client.

**Features:**
- Builds Bearer Authorization and JSON Content-Type headers.
- Uses model `openai/gpt-4o-mini`.
- Uses the supplied offline `mock_llm.post()` by default.
- Retries HTTP 429 up to three times with exponential delays of 0.05, 0.10 and 0.20 seconds.
- Raises clear errors for HTTP 400, 401 and 404 without retrying.
- Detects `finish_reason="length"` and issues a warning.
- Supports live mode using `LLM_MODE=live` and reads the API key from `OPENROUTER_API_KEY`. No API key is stored in the source code.

**Test results:**

| Demonstration | Result |
|---|---|
| Missing Authorization header | HTTP 401 |
| Wrong endpoint URL | HTTP 404 |
| `max_tokens=3` | `finish_reason="length"` and warning |
| Asking name without conversation history | "I do not know your name." |
| Asking name with earlier conversation history | "Your name is Asha." |
| 30 successful calls after reset | 3 rate limits recovered; 33 total mock calls |

`mock_llm.reset()` was called before each independent demonstration.

Test script: `src/test_llm_client.py`

**Live mode configuration:**

Set `LLM_MODE=live` and provide `OPENROUTER_API_KEY` securely through the environment. Live mode was not called during testing; all demonstrations used the offline mock.


### Task 2 — Prompt Design and Few-Shot Classification (6 marks)

Used LangChain `ChatPromptTemplate.from_messages`, the pipe operator and `StrOutputParser` to build the ticket classification chain. The plain Python function converts LangChain messages into the format expected by `call_llm`.

Classified 146 readable tickets after excluding four tickets containing `...`. Used 13 examples from `data/raw/few_shot_examples.csv`.

**Classification results:**

| Prompt | Valid Labels | Correct | Accuracy | Recovered Rate Limits |
|---|---:|---:|---:|---:|
| Weak | 0/146 | 0 | 0.00% | 18 |
| Strong zero-shot | 146/146 | 123 | 84.25% | 18 |
| Few-shot | 146/146 | 142 | 97.26% | 18 |

Few-shot prompting improved accuracy by 13.01 percentage points compared with strong zero-shot prompting.

**Four remaining few-shot errors:**

| Ticket ID | Actual Category | Predicted Category |
|---|---|---|
| T0041 | plan_change | billing |
| T0094 | cancellation | signal |
| T0110 | signal | cancellation |
| T0136 | signal | cancellation |

All four tickets contain two intents or issues. The classifier sometimes prioritizes a secondary issue or a negated intent instead of the customer's actual requested action.

**Proposed improvement:** Use intent prioritization to identify the customer's requested action, distinguish it from background information, and handle negation carefully. Add more few-shot examples covering multiple intents and explicit negation.

**Chain-of-thought:** Chain-of-thought prompting may help with complex tickets involving multiple issues, ambiguous requests or multi-step reasoning. It is not necessary here because classification requires only one of four labels, and few-shot prompting already achieves 97.26% accuracy with lower token cost.

Output: `outputs/ticket_classification.csv`

Script: `src/partd_classification.py`


### Task 3: Structured Ticket Extraction

Implemented structured ticket extraction using Pydantic validation and LangChain's `PydanticOutputParser`.

**Schema validation tests**
- String urgency `"3"` was successfully converted to integer `3` without a validation error.
- Urgency value `9` raised a `less_than_equal` validation error on the `urgency` field because it exceeds the allowed maximum.
- Invalid category `refund` raised a `literal_error` validation error on the `category` field because it is not one of the permitted categories.

**Extraction results**

| Metric | Result |
|---|---:|
| Total tickets | 150 |
| Valid on first attempt | 118 |
| Valid after one retry | 28 |
| Manual review | 4 |
| First-attempt invalid JSON | 16 |
| First-attempt schema errors | 16 |
| Valid records wanting refund | 31 |
| Valid records with null subscriber ID | 75 |
| Recovered rate limits | 23 |
| Total mock calls | 209 |

The 16 invalid JSON responses included 12 responses wrapped in chatty prose and 4 unreadable tickets. The 16 schema errors consisted of 6 records with urgency `7` and 10 records with invalid categories.

The extraction process retried parsing failures up to two times. It successfully recovered 28 tickets; the remaining 4 unreadable tickets were marked `manual_review` rather than being accepted with invalid data.

**Production consideration:** Manual-review records should be routed to a human support agent, logged for audit, and excluded from automated retention decisions until corrected.

**Output:** `outputs/ticket_extractions.jsonl`  
**Script:** `src/partd_extraction.py`  
**Schema:** `src/ticket_schemas.py`

### Task 4: Retrieval-Augmented Generation (RAG)

Implemented a policy-based RAG system using ChromaDB, Sentence Transformers and the `all-MiniLM-L6-v2` embedding model.

**Document processing**
- Loaded five policy documents.
- Used chunk size 400 and overlap 60.
- Created 13 policy chunks.
- Generated 384-dimensional embeddings.
- Used ChromaDB with cosine distance.

**Retrieval evaluation**

| Metric | Result |
|---|---:|
| Answerable questions | 12 |
| Unanswerable questions | 4 |
| Top-1 accuracy | 12/12 |
| Top-3 accuracy | 12/12 |
| Keyword baseline accuracy | 9/12 |
| Answerable top-1 similarity range | 0.334-0.6366 |

Semantic search identifies the meaning and intent of a query, even when the wording differs from the policy document. Keyword matching depends on exact or similar words and may miss relevant information when synonyms or alternative phrases are used.

Unanswerable question similarities were 0.0694, -0.0466, 0.2954 and 0.3037. The international roaming question had the highest similarity among the four unanswerable questions (0.3037). However, this score is still below the selected rejection threshold of 0.32, and the policy documents do not provide an answer about international roaming. Similarity indicates semantic proximity, not proof that the retrieved policy supports an answer.

**Similarity threshold and answer evaluation**

Selected a similarity threshold of 0.32, approximately the midpoint between the lowest answerable and highest unanswerable similarity scores.
The gap between the lowest answerable similarity (0.334) and the highest unanswerable similarity (0.3037) is approximately 0.0303. This is a relatively narrow margin, so borderline queries may be affected by changes in the embedding model or policy documents.

| Metric | Result |
|---|---:|
| Grounded answerable facts correct | 12/12 |
| Unanswerable questions correctly rejected | 4/4 |
| Recovered rate limits | 3 |

The grounded RAG system answered using retrieved policy context and returned the exact fallback response for questions below the threshold. With the ungrounded prompt, the model returned the same confident but invented answer for every question, including questions that could not be answered from the policy documents.

**Chunk-size comparison**

| Metric | 400/60 | 200/30 |
|---|---:|---:|
| Total chunks | 13 | 25 |
| Expected facts in top 3 | 12/12 | 11/12 |
| Grounded answers correct | 12/12 | 8/12 |

The larger chunks preserved more surrounding policy information, improving answer accuracy. Smaller chunks sometimes separated key facts from the context needed to answer correctly.

**Conclusion:** The 400/60 configuration was selected because it achieved better retrieval and grounded answer accuracy.

**Output:** `outputs/rag_eval.csv`  
**Script:** `src/partd_rag.py`  
**Policies:** `data/policies/`

### Task 5: Retention Copilot

**Objective:** Generate policy-grounded retention recommendations for the 15 subscribers in `outputs/retention_priority.csv`.
| Condition | Recommended action |
|---|---|
| High risk and 3 or more failed recharges | Auto-renew setup call and 7-day grace extension |
| High risk, fewer than 3 failed recharges, and tenure at least 12 months | 15% loyalty discount |
| Other High-risk subscribers | Free add-on pack for 2 months |
| Medium or Low risk | No retention offer |


**Implementation:**
- Created `src/copilot.py` with `build_brief(subscriber_id)`.
- Used SQLite to retrieve subscriber tenure and six-month failed recharge counts.
- Reused the shared feature builder in `src/features.py`.
- Loaded `outputs/churn_model.joblib` and verified model probabilities against the Part B retention priority file. All 15 probabilities matched to four decimal places.
- Retrieved the top 3 policy chunks using the existing ChromaDB RAG system.
- Used the `RetentionBrief` Pydantic schema to validate generated JSON.
- Implemented up to two retries after the initial validation attempt.
- Retrieved subscriber segment names from `outputs/segments.csv`.
- Saved the results to `outputs/retention_briefs.jsonl`.

**Risk bands:**

| Risk band | Churn probability | Subscribers |
|---|---|---:|
| High | >= 0.40 | 14 |
| Medium | >= 0.20 and < 0.40 | 1 |
| Low | < 0.20 | 0 |

**Retention recommendation results:**

| Recommended action | Subscribers |
|---|---:|
| Auto-renew setup call and 7-day grace extension | 4 |
| 15% loyalty discount on next three recharges | 4 |
| Free add-on pack for 2 months | 6 |
| No retention offer | 1 |
| **Total** | **15** |

**Validation results:**
- Total subscribers processed: 15
- Valid briefs: 15
- Manual reviews: 0
- Correct policy source (`retention_offers_policy.txt`): 15/15
- Required JSON fields present: 15/15
- All recommendations follow the configured retention policy rules.

**Limitations:** The available database does not contain a history of retention offers accepted during the previous 180 days. Therefore, eligibility under this policy condition could not be independently verified. The generated recommendations should be reviewed by the retention desk, which must approve and log offers before activation.

## 7. Limitations and Next Steps

### Current Limitations

- The project uses synthetic subscriber, recharge and support-ticket data. Results do not represent actual Tata Play customer outcomes.
- The LLM demonstrations use the supplied offline mock by default. Live API mode is supported but was not used during evaluation.
- The retention database does not contain the history of offers accepted during the previous 180 days. Therefore, eligibility under this policy condition could not be independently verified.
- The churn model and retention recommendations require further evaluation using real, production-quality data before operational deployment.
- Generated retention offers require approval and logging by the retention desk before activation.

### Next Steps

1. Validate the churn model using real historical subscriber data.
2. Integrate the copilot with an authorized customer support system.
3. Add retention offer history and eligibility checks.
4. Evaluate live LLM performance, latency, cost and reliability.
5. Monitor model performance and retention outcomes over time.

### Project Completion

Parts A, B, C and D have been implemented and documented. The project includes data engineering, SQL analytics, churn prediction, subscriber segmentation, revenue-at-risk prioritization, ticket classification, structured extraction, policy RAG and a retention copilot.