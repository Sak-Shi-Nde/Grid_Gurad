# GridGuard — Mathematical & Algorithmic Intuition

This document explains the mathematical formulation, hyperparameters, and practical trade-offs of every statistical and machine learning method implemented in GridGuard.

---

## 1. Feature Scaling (`StandardScaler`)
Many distance-based and margin-based algorithms (**LOF**, **One-Class SVM**, **K-Means**, **PCA**) depend on Euclidean distances or inner products. Because `total_kwh` ranges from `0–80+` while `rolling_14d_cv` ranges from `0–3` and `is_weekend` is `{0, 1}`, unscaled features let large-magnitude columns dominate distances.

$$x_{\text{scaled}} = \frac{x - \mu_{\text{train}}}{\sigma_{\text{train}}}$$

- **Anti-leakage rule:** $\mu_{\text{train}}$ and $\sigma_{\text{train}}$ are fitted **only** on the chronological training period (`<= 2013-07-11`).

---

## 2. Statistical Anomaly Detection (Module E)

### 2.1 Causal Consumer Z-Score
Measures how many historical standard deviations today's reading $x_t$ lies away from the consumer's past mean $\mu_{t-1}$:

$$z_t = \frac{x_t - \mu_{t-1}}{\max(\sigma_{t-1}, \epsilon)}$$

- Flagged when $|z_t| \ge 3.0$ (with `history_days >= 7`).
- **Limitation (Masking Effect):** Right-skewed consumption (`skewness = 4.78` in our dataset) and prior spikes inflate $\sigma_{t-1}$, shrinking $|z_t|$ and hiding subsequent moderate drops.

### 2.2 Causal Interquartile Range (IQR)
Non-parametric spread computed from past quartiles $Q_1, Q_3$ up to $t-1$:

$$\text{IQR} = Q_3 - Q_1, \quad \text{Lower} = \max(0, Q_1 - k \cdot \text{IQR}), \quad \text{Upper} = Q_3 + k \cdot \text{IQR}$$

- **Limitation:** Because electricity consumption is bounded below by $0$, $Q_1 - 1.5 \cdot \text{IQR}$ often falls $\le 0$, making IQR insensitive to sudden drops toward zero unless guarded by active-baseline thresholds.

### 2.3 Historical 14-Day Rolling Baseline Deviation
Compares today's reading $x_t$ against the consumer's recent 14-day window $\bar{x}_{t-14:t-1}$:

$$\text{pct\_dev}_t = \frac{x_t - \bar{x}_{t-14:t-1}}{\max(\bar{x}_{t-14:t-1}, \epsilon)} \times 100, \quad z_{\text{roll}, t} = \frac{x_t - \bar{x}_{t-14:t-1}}{\max(s_{t-14:t-1}, 0.1)}$$

- Captures seasonal drift (~50% Winter vs. Summer swing) and detects **both** sudden drops ($\le -50\%$) and sudden surges ($\ge +150\%$).

---

## 3. Unsupervised Machine Learning Detectors (Module F)

### 3.1 Isolation Forest
- **Intuition:** Instead of profiling normal points, Isolation Forest recursively partitions space using random feature and split-value choices. Anomalies sit in sparse regions and are isolated closer to the root of each tree (shorter path length $h(x)$).
- **Anomaly Score:**
  $$s(x, n) = 2^{-\frac{E(h(x))}{c(n)}}$$
  where $c(n)$ is the average path length of an unsuccessful Binary Search Tree search. Values close to $1$ indicate strong outliers; scikit-learn shifts this via `decision_function`, which GridGuard negates so higher scores mean more anomalous.
- **Key Hyperparameters:** `n_estimators=150`, `contamination=0.03`.

### 3.2 Local Outlier Factor (LOF, `novelty=True`)
- **Intuition:** Compares the local density around point $x$ to the local densities of its $k$ nearest neighbors ($k = 25$).
- **Reachability Distance & Local Reachability Density:**
  $$\text{reach-dist}_k(x, o) = \max(k\text{-distance}(o), d(x, o))$$
  $$\text{lrd}_k(x) = \left( \frac{\sum_{o \in N_k(x)} \text{reach-dist}_k(x, o)}{|N_k(x)|} \right)^{-1}$$
  $$\text{LOF}_k(x) = \frac{\sum_{o \in N_k(x)} \frac{\text{lrd}_k(o)}{\text{lrd}_k(x)}}{|N_k(x)|}$$
- $\text{LOF}_k(x) \approx 1$ indicates density matching neighbors; $\text{LOF}_k(x) \gg 1$ indicates a sparser local outlier. Using `novelty=True` allows scoring unseen/uploaded data against the fitted training neighborhood.

### 3.3 One-Class SVM (RBF Kernel)
- **Intuition:** Maps data into an infinite-dimensional feature space via the RBF kernel $K(x, x') = \exp(-\gamma \|x - x'\|^2)$ and finds the maximum-margin hyperplane separating normal data from the origin.
- **Hyperparameter $\nu$ (`ocsvm_nu=0.03`):** Simultaneously serves as an upper bound on the fraction of training errors (margin outliers) and a lower bound on the fraction of support vectors.
- **Complexity Mitigation:** Because kernel SVM training scales $O(n^2)$–$O(n^3)$, GridGuard fits on a deterministic `8,000`-sample subset of scaled training observations.

---

## 4. Consumer Clustering & Dimensionality Reduction (Module G)

### 4.1 K-Means & Elbow Method
Minimizes Within-Cluster Sum of Squares (inertia):

$$J = \sum_{j=1}^{k} \sum_{x_i \in C_j} \|x_i - \mu_j\|^2$$

### 4.2 Silhouette Score
For consumer $i$, let $a(i)$ be mean intra-cluster distance and $b(i)$ be mean distance to the nearest neighboring cluster:

$$s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))} \in [-1, 1]$$

- Achieved **`0.3787`** at $k = 4$ across `115` consumers (`Moderate Stable`, `Consistently Low`, `Consistently High`, and `Very Low / Intermittent`).

### 4.3 PCA (2D Projection)
Projects the 7 standardized consumer-profile features onto orthogonal principal components maximizing captured variance for interpretable 2D scatter plots.

---

## 5. Investigation Priority Heuristic (Module H)
Weighted linear combination on $[0, 100]$:

$$\text{RiskScore} = 25 \cdot D_{\text{mag}} + 20 \cdot R_{\text{repeat}} + 25 \cdot S_{\text{drop}} + 20 \cdot A_{\text{votes}} + 10 \cdot T_{\text{dur}}$$

where each normalized component lies in $[0, 1]$:
- $D_{\text{mag}}$: scaled baseline deviation magnitude
- $R_{\text{repeat}}$: past 14-day unusual event frequency
- $S_{\text{drop}}$: active sustained drop strength or consecutive zero streak
- $A_{\text{votes}}$: independent detector consensus (out of 6 statistical + ML models)
- $T_{\text{dur}}$: duration of consecutive abnormal/zero days
