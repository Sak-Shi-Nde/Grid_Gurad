# GridGuard — Data Science Internship Interview Preparation Guide

All 16 core questions below pair a **Simple Intuition** (clear plain-language answer) with a **Technically Detailed Explanation** grounded in GridGuard's actual implementation and observed results.

---

### 1. Why did you select this problem?
- **Simple Intuition:** Electricity utilities lose money every year from meter faults and unauthorized usage, but human engineers cannot manually inspect millions of smart-meter readings. GridGuard turns raw meter logs into a ranked shortlist of cases worth inspecting.
- **Technically Detailed Explanation:** Smart-meter anomaly detection is a realistic, high-impact **unsupervised time-series problem** that tests every stage of the Data Science lifecycle: messy real-world schema/null cleaning (`4,000,000` half-hourly rows), strong seasonality (`13.22 kWh/day` Winter vs. `8.82 kWh/day` Summer), leakage-free rolling feature engineering, multi-paradigm unsupervised detection, clustering, and honest evaluation without ground-truth theft labels.

---

### 2. What is anomaly detection?
- **Simple Intuition:** Anomaly detection finds data points or patterns that behave noticeably differently from what is normally expected.
- **Technically Detailed Explanation:** Formally, anomaly detection identifies observations $x_t$ that deviate significantly from the underlying data-generating distribution or local neighborhood structure. In time series like GridGuard, anomalies include **point anomalies** (a sudden 1-day meter spike), **contextual anomalies** (a 75% drop during Winter when heating load is usually high), and **collective anomalies** (several consecutive near-zero days).

---

### 3. What is the difference between supervised and unsupervised learning?
- **Simple Intuition:** Supervised learning learns from labeled examples (like past confirmed theft cases), whereas unsupervised learning finds unusual patterns or groups when no labels exist.
- **Technically Detailed Explanation:** Supervised models minimize a loss against ground-truth targets $y \in \{0, 1\}$. Unsupervised models learn structure directly from feature distributions $P(X)$—such as path isolation depth (Isolation Forest), local density (LOF), support boundaries (One-Class SVM), or cluster centroids (K-Means). Because the Low Carbon London dataset has **zero theft labels**, GridGuard uses unsupervised detection on real data and reserves supervised metrics (`Precision`, `Recall`, `F1`, `ROC-AUC`) strictly for our controlled `data/synthetic/` benchmark.

---

### 4. How does Isolation Forest work?
- **Simple Intuition:** If you randomly slice a scatter plot with straight lines, normal crowded points take many cuts to isolate, while lone outliers get isolated in just a few cuts.
- **Technically Detailed Explanation:** Isolation Forest builds an ensemble of random binary trees (iTrees) by randomly choosing a feature and a split threshold between its min and max. Anomalies exhibit shorter average path lengths $E(h(x))$ from root to leaf, mapped to an anomaly score $s(x, n) = 2^{-E(h(x))/c(n)}$. In GridGuard (`n_estimators=150`), Isolation Forest ran in `0.90s` and strongly isolated global high-magnitude outliers (`36.33 kWh` mean when flagged), though it missed sustained partial drops on high-usage consumers that stayed inside global household ranges.

---

### 5. How does Local Outlier Factor (LOF) work?
- **Simple Intuition:** LOF checks whether a data point lives in a much emptier neighborhood than its nearest neighbors do.
- **Technically Detailed Explanation:** LOF computes each point's local reachability density ($\text{lrd}_k$) from its $k$ nearest neighbors (`n_neighbors=25`) and takes the ratio of its neighbors' densities to its own. Unlike global thresholds, LOF adapts to clusters of different densities—which is why in GridGuard, LOF flagged anomalies across **all `115` consumers** (`13.61 kWh` mean when flagged) rather than only high-consumption households. Using `novelty=True` lets us score unseen future/uploaded data without refitting.

---

### 6. What is One-Class SVM?
- **Simple Intuition:** One-Class SVM draws a tight flexible boundary around "normal" data points; anything falling outside that boundary is flagged as unusual.
- **Technically Detailed Explanation:** Using an RBF kernel $K(x, x') = \exp(-\gamma \|x - x'\|^2)$, One-Class SVM maps normal training samples into high-dimensional space and solves a quadratic optimization problem to separate them from the origin with maximum margin, where hyperparameter $\nu$ (`0.03`) bounds the fraction of training margin outliers. Because kernel SVM scales $O(n^2)$–$O(n^3)$, GridGuard fits it on a deterministic `8,000`-row scaled training sample (`0.19s` fit time).

---

### 7. Why is feature scaling important?
- **Simple Intuition:** If one column is measured in hundreds of kWh and another is between `0` and `1`, distance-based models will almost completely ignore the `0–1` column unless we put them on the same scale.
- **Technically Detailed Explanation:** Distance and kernel algorithms (**LOF**, **One-Class SVM**, **K-Means**, **PCA**) compute Euclidean norms $\|x_i - x_j\|_2$ or inner products. Without `StandardScaler`, large-variance features dominate gradients and distances. Crucially, GridGuard fits `StandardScaler` **only** on the chronological training split (`<= 2013-07-11`) so test-period variance never leaks into scaling parameters.

---

### 8. What is K-Means?
- **Simple Intuition:** K-Means groups similar consumers together by repeatedly placing $k$ cluster centers and assigning each consumer to its closest center until the groups stop changing.
- **Technically Detailed Explanation:** K-Means partitions $N$ scaled consumer feature vectors into $k$ clusters by minimizing Within-Cluster Sum of Squares (inertia) $\sum_{j=1}^k \sum_{x \in C_j} \|x - \mu_j\|^2$ via alternating assignment and centroid-update steps. In GridGuard, we cluster consumers across 7 behavioral metrics (`mean_daily_kwh`, `std_daily_kwh`, `cv`, `peak_to_avg_ratio`, `unusual_reading_rate`, `mean_abs_baseline_dev_pct`, `zero_day_rate`), discovering 4 clear behavioral profiles.

---

### 9. What is the Elbow Method?
- **Simple Intuition:** As you add more clusters, points get closer to their centers, so error drops—the "elbow" is the bend where adding more clusters stops giving big improvements.
- **Technically Detailed Explanation:** By plotting K-Means inertia against $k \in [2, 8]$, we look for diminishing marginal reduction in WCSS. Because inertia decreases monotonically and elbows can be subjective, GridGuard pairs the Elbow curve with the **Silhouette Score** to select $k = 4$.

---

### 10. What is a Silhouette Score?
- **Simple Intuition:** It measures how well each consumer fits inside its own cluster compared to the nearest neighboring cluster, from `-1` (wrong cluster) to `+1` (well separated).
- **Technically Detailed Explanation:** For sample $i$, $s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))}$, where $a(i)$ is mean intra-cluster distance and $b(i)$ is mean nearest-cluster distance. GridGuard evaluates Silhouette across $k \in [2, 8]$ and achieves **`0.3787`** at $k = 4$, clearly separating `Very Low / Intermittent Usage` (`MAC000037`) and `Consistently High Consumption` (`15` homes) from `Moderate Stable` (`73` homes).

---

### 11. What is data leakage?
- **Simple Intuition:** Data leakage happens when a model accidentally peeks at future answers or test data while training, making performance look unrealistically good.
- **Technically Detailed Explanation:** In time-series anomaly detection, computing a rolling average across `[t-7 .. t+7]` or fitting `StandardScaler` on the entire timeline leaks future spikes/drops into past predictions. GridGuard eliminates leakage by: (1) shifting every consumer's series with `.shift(1)` before `.rolling()` and `.expanding()` calculations, (2) splitting ML training chronologically (`<= 2013-07-11`), and (3) verifying zero leakage with an automated unit test (`test_build_daily_features_has_no_future_data_leakage`).

---

### 12. How did you handle missing values?
- **Simple Intuition:** Instead of blindly filling missing meter readings with zeros or averages—which could look like fake power outages—we converted `'Null'` markers to `NaN`, flagged them transparently, and kept records honest.
- **Technically Detailed Explanation:** Module A discovered `114` literal `'Null'` strings in `consumption_kwh` and `2,761` exact duplicate rows. Module B removed exact duplicates, converted `'Null'`/`<0` values to `NaN` with an explicit `is_missing_reading` flag, detected `768` irregular timestamp intervals, and optionally supports bounded linear interpolation (`is_imputed=True`) while keeping `impute_short_gaps=False` on the canonical table so real dropouts are never disguised as consumption.

---

### 13. How did you evaluate an unsupervised model?
- **Simple Intuition:** Since the real dataset has no "theft" labels, we didn't invent accuracy numbers—instead, we tested our models on a separate dataset with known injected faults and also checked whether alert rates stay consistent over time.
- **Technically Detailed Explanation:** GridGuard uses a two-part scientific validation strategy:
  1. **Controlled Synthetic Benchmark (`data/synthetic/`):** We injected 4 realistic scenarios (`sudden_sustained_drop`, `zero_flatline_fault`, `intermittent_tampering`, `meter_spike_fault`) into real baseline histories and measured Confusion Matrix, Precision, Recall, F1, ROC-AUC (`0.9895` for Risk Score), and PR-AUC (`0.2954`).
  2. **Real-Data Stability & Sensitivity:** Checked out-of-sample detection rate consistency between Train (`<= 2013-07-11`) and Test (`> 2013-07-11`) periods (`3.00%` vs. `2.81%` on Isolation Forest) and swept contamination from `0.01` to `0.10`.

---

### 14. What are false positives?
- **Simple Intuition:** A false positive is a false alarm—flagging a normal household as suspicious when nothing illegal or faulty actually happened.
- **Technically Detailed Explanation:** In anomaly detection, $\text{FP}$ occurs when a legitimate event (vacations, holiday guests, new electric heating, or tariff changes) deviates from prior baselines. On our synthetic benchmark, raw precision was `~0.04–0.07` because real households naturally have occasional unusual days (~3–6%). That is why GridGuard ranks alerts with a `0–100` heuristic—narrowing `83,520` daily records down to just **`39` High-priority cases (`0.05%`)** for human review.

---

### 15. Why is an anomaly not necessarily electricity theft?
- **Simple Intuition:** A sudden drop in electricity usage might just mean the family went on vacation or their meter broke—it doesn't prove anyone stole power.
- **Technically Detailed Explanation:** Smart-meter readings measure net metered consumption without physical context. Sudden drops can stem from vacancy, solar PV installation, appliance replacement, or meter communication faults; spikes can stem from winter electric heating or EV charging. Therefore, GridGuard treats every flagged record strictly as an **investigation candidate** and explicitly separates `Potential meter malfunction`, `Potential unauthorized consumption`, and `Unusual consumption`.

---

### 16. What are the limitations of the project?
- **Simple Intuition:** Without real confirmed theft cases or outside context like home size and weather, the system can spot unusual patterns well, but a human still needs to verify why they happened.
- **Technically Detailed Explanation:**
  1. **No ground-truth real-world theft labels:** Real-world precision/recall cannot be measured until utility field inspections confirm outcomes.
  2. **Missing exogenous covariates in the daily model:** Weather/temperature (`Winter` vs. `Summer` drives ~50% load changes) and dynamic price responses (`Tariffs.xlsx`) are not yet joined directly into the ML feature matrix.
  3. **Daily aggregation trade-off:** Aggregating to daily kWh makes multi-year ML tractable and fast, though subtle intra-day tampering (e.g., nighttime-only bypass) requires sub-daily/hourly anomaly features in future iterations.
