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

**Status:** Pending implementation.

This section will document the churn prediction workflow, model development, evaluation metrics, and reported results after Part B is completed.

Expected output files:

- `outputs/churn_model.joblib`
- `outputs/test_scores.csv`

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

## 7. Limitations and Next Steps

### Current Limitations

- The current Part A work focuses on data preparation and SQL analysis.
- Churn prediction, subscriber segmentation, retention prioritization, and support copilot evaluation are not yet documented as completed.
- The project uses generated/mock data and a mock LLM client; results should not be treated as actual Tata Play customer or production system results.

### Next Steps

1. Complete Part B churn prediction and record the required evaluation results.
2. Complete Part C subscriber segmentation and retention prioritization.
3. Complete Part D support ticket classification, extraction, RAG evaluation, and retention briefs.
4. Update the reproduction commands and README with the final scripts, metrics, and outputs.
5. Verify all required deliverables before final GitHub submission.
