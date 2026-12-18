# GridGuard — Module B: Preprocessing & Cleaning Decision Log

## 1. Row Accounting
- **Initial Raw Rows:** 4,000,000
- **Final Cleaned Rows:** 3,997,239
- **Total Rows Removed:** 2,761
- **Unique Consumers Retained:** 115
- **Cleaned Date Range:** 2011-12-06 13:00:00 to 2014-02-28 00:00:00

## 2. Cleaning Decisions Applied
- **Missing `consumer_id` rows dropped:** 0
- **Invalid timestamp rows dropped:** 0
- **Exact duplicate rows removed:** 2,761
- **Conflicting `(consumer_id, timestamp)` duplicates removed:** 0
- **Negative readings (`< 0` kWh) converted to `NaN`:** 0
- **Null / unparseable readings detected:** 114
- **Short-gap interpolation enabled:** `False` (imputed: 0, remaining `NaN`: 114)

## 3. Timestamp Consistency Inspection
- **Expected Interval:** 30.0 minutes
- **Irregular Intervals Detected:** 768
  - Gaps longer than 30.0 min: 540
  - Intervals shorter than 30.0 min: 228

## 4. Outlier Inspection Policy
- **Policy:** Extreme positive readings are preserved intentionally as candidate anomalies.
- **Outliers Deleted:** 0
- **Global IQR Upper Fence (`Q3 + 1.5*IQR`):** 0.5485 kWh (377,796 readings above fence — **retained**)
- **99.9th Percentile:** 3.369 kWh (3,997 readings above — **retained**)
- **Maximum Preserved Reading:** 7.567 kWh
- **Zero-kWh Readings Preserved:** 112,593
