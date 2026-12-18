# GridGuard — Module A: Data Quality Report

## 1. Dataset Overview
- **Total Rows:** 4,000,000
- **Total Columns:** 4
- **Unique Consumers:** 115
- **Date Range:** 2011-12-06 13:00:00 to 2014-02-28 00:00:00 (814 days)
- **Invalid Timestamps:** 0

## 2. Column Schema & Meaning
| Column | Raw Dtype | Description |
| :--- | :--- | :--- |
| `consumer_id` | `string` | Unique anonymized smart-meter / household identifier (e.g., LCLid such as MAC000002). |
| `tariff_type` | `string` | Optional electricity tariff plan: 'Std' (standard flat rate) or 'ToU' (dynamic Time-of-Use pricing trial). |
| `timestamp` | `str` | Measurement timestamp indicating the end of each recording interval (half-hourly in the Low Carbon London dataset). |
| `consumption_kwh` | `str` | Electricity consumed during the preceding measurement interval, measured in kilowatt-hours (kWh). |

## 3. Missing Values & Duplicates
| Column | Missing / Null Count | Missing (%) |
| :--- | ---: | ---: |
| `consumer_id` | 0 | 0.0000% |
| `tariff_type` | 0 | 0.0000% |
| `timestamp` | 0 | 0.0000% |
| `consumption_kwh` | 114 | 0.0029% |

- **Exact Duplicate Rows:** 2,761
- **Duplicate `(consumer_id, timestamp)` Keys:** 2,761

## 4. Reading Validity Checks
- **Sentinel `'Null'`/`'NA'` Strings:** 114
- **Non-numeric Unparseable Readings:** 0
- **Negative Readings (< 0 kWh):** 0
- **Zero Readings (== 0 kWh):** 112,664 (2.82%)

## 5. Consumption Distribution Summary (kWh / half-hour)
- **Valid Readings:** 3,999,886
- **Mean:** 0.232644
- **Std Dev:** 0.339543
- **Min / Median / Max:** 0.0 / 0.128 / 7.567
- **Skewness:** 4.7818

## 6. Tariff Breakdown
- **`Std`:** 3,000,000 rows
- **`ToU`:** 1,000,000 rows
