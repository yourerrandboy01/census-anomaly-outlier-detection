# Census Anomaly & Outlier Detection

An unsupervised anomaly-detection project in Python that identifies unusual or extreme demographic and work-hour records in census data using `IsolationForest` without requiring labeled targets[cite: 15, 16].

---

## Dataset & Detection Overview
* **Dataset:** Adult Census Income (`scikit-learn/adult-census-income`) loaded via Hugging Face.
* **Cleaned Records:** **32,537** rows after normalizing column names, standardizing `"?"` placeholders, removing exact duplicates, and validating numeric features[cite: 15].
* **Detection Summary:**
  * **Normal Records (`is_anomaly = 0`):** **31,560**[cite: 15]
  * **Anomalies Detected (`is_anomaly = 1`):** **977** (~3.0% contamination rate)[cite: 15]

---

## Feature Scaling & Model Approach
* **Numeric Features Evaluated:** `age`, `fnlwgt`, `education_num`, `capital_gain`, `capital_loss`, and `hours_per_week`[cite: 15].
* **Preprocessing:** Standardized features with `StandardScaler` so large-scale variables (`fnlwgt`, `capital_gain`, `capital_loss`) do not overpower smaller-scale features (`age`, `hours_per_week`)[cite: 15].
* **Model:** `IsolationForest` (`n_estimators=150`, `contamination=0.03`, `random_state=42`) to isolate extreme and rare multivariate combinations[cite: 15, 16].

---

## Key Anomaly Findings
* **Top Anomaly Scores:** The highest anomaly scores (`0.1228`–`0.1507`) appear on records combining capped/extreme `capital_gain` (`99999`) with high weekly hours (`60–80` hours/week) across occupations such as `Prof-specialty`, `Sales`, and `Exec-managerial`[cite: 15].
* **Practical Value for Data Auditing:** Flagging extreme combinations automatically surfaces potential top-coded values, data-entry spikes, or edge cases that warrant manual review before statistical reporting[cite: 15, 16].

---

## Visual Output
![Census Anomaly Detection](census_anomaly_detection.png)[cite: 16]

* **Left Panel:** `hours_per_week` vs. `capital_gain` scatter plot highlighting detected anomalies (`is_anomaly = 1`) against normal records (`is_anomaly = 0`)[cite: 16].
* **Right Panel:** Distribution of `IsolationForest` anomaly scores relative to the outlier cutoff threshold (~`0.00`)[cite: 16].

---

## Tech Stack
* **Platform:** Google Colab
* **Libraries:** `datasets` (Hugging Face), `pandas`, `numpy`, `scikit-learn`, `matplotlib`[cite: 15, 16]
