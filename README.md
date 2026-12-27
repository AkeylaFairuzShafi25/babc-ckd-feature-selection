# Binary Artificial Bee Colony for CKD Feature Selection

Feature selection using **Binary Artificial Bee Colony (Binary ABC)** for **Chronic Kidney Disease (CKD)** classification with a **K-Nearest Neighbors (KNN)** classifier.

This project was developed as a Swarm Intelligence course project. It investigates whether a compact subset of clinical attributes selected by a wrapper-based Binary ABC search can maintain or improve KNN classification performance compared with using all candidate features.

## Project Overview

The experiment uses the `ckd-dataset-v2.csv` dataset, containing 200 records and 29 columns. The target is the `class` column (`ckd` or `notckd`). After excluding diagnosis-derived columns and separating the target, 25 candidate features remain.

Binary ABC searches for a binary feature mask:

- `1`: include the feature.
- `0`: exclude the feature.

Each candidate mask is evaluated with KNN (`k = 3`) using a fitness function that balances cross-validation accuracy and feature-set compactness.

## Dataset

- **Dataset:** [Risk Factor Prediction of Chronic Kidney Disease — UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/857/risk+factor+prediction+of+chronic+kidney+disease)
- **Records:** 200
- **Original columns:** 29
- **Candidate features:** 25
- **Class distribution:** 128 `ckd` records and 72 `notckd` records

The notebook reads the CSV using a semicolon separator and skips two metadata rows:

```python
pd.read_csv("ckd-dataset-v2.csv", sep=";", skiprows=[1, 2])
```

The following columns are excluded from the feature matrix:

| Column | Reason |
|---|---|
| `class` | Target label; separated from the input features. |
| `affected` | A direct copy of the target label. |
| `stage` | Diagnosis-derived disease stage. |
| `grf` | A strong diagnosis-related indicator excluded to reduce target leakage. |

The raw dataset is not included in this repository. Obtain it from the UCI source and follow the dataset's current terms of use and attribution requirements.

## Methodology

### 1. Preprocessing

1. Read the dataset and repair several range values that were automatically converted to date-like strings by spreadsheet software.
2. Convert 13 range-based attributes into ordinal integer codes according to their lower-bound order.
3. Encode the target as `ckd = 1` and `notckd = 0`.
4. Apply Min-Max scaling for KNN.

### 2. Baseline KNN

A KNN classifier using all 25 candidate features is evaluated as the baseline. The notebook compares several odd values of `k` and uses `k = 3` for the subsequent experiments.

### 3. Binary ABC Feature Selection

Each food-source candidate is represented by a 25-bit binary vector. The implementation uses a single-bit-flip neighborhood operator and the three bee phases:

- **Employed bees:** explore neighboring feature masks and retain improvements.
- **Onlooker bees:** select candidate sources with probabilities proportional to their fitness.
- **Scout bees:** replace stagnating sources with randomly generated masks.

The fitness function is:

\[
Fitness(mask) = 0.9 \times Accuracy_{CV}(mask) + 0.1 \times \left(1 - \frac{n_{selected}}{25}\right)
\]

An empty feature mask receives a fitness value of `0.0`.

### 4. Experimental Settings

| Parameter | Setting |
|---|---:|
| Classifier | KNN |
| Number of neighbors (`k`) | 3 |
| Colony size | 20 |
| Maximum iterations | 30 |
| Limit | 10 |
| Neighborhood operator | Single-bit flip |
| Accuracy weight | 0.9 |
| Feature-reduction weight | 0.1 |
| Inner cross-validation | Stratified 5-fold |
| Outer evaluation | Stratified 5-fold nested evaluation |
| Seeds per outer fold | 3 |

### 5. Evaluation

The notebook contains both an 80:20 single-split experiment and a nested 5-fold evaluation. **The nested 5-fold results are treated as the primary results** because every record is evaluated once in an outer test fold.

For each outer fold, the notebook searches for feature masks on the outer training partition using three random seeds, selects the candidate with the highest training fitness, and evaluates it on the held-out outer fold. Baseline KNN with all 25 features is evaluated on the same outer folds.

## Results

### Primary results: nested 5-fold evaluation

| Metric | Baseline: all 25 features | Binary ABC-selected features |
|---|---:|---:|
| Average number of features | 25 | 4.8 ± 0.75 |
| Accuracy | 0.950 ± 0.022 | **0.985 ± 0.020** |
| Recall (`ckd` class) | 0.921 ± 0.037 | **0.992 ± 0.015** |
| F1-score | 0.959 ± 0.020 | **0.988 ± 0.015** |

Binary ABC reduced the feature set from 25 features to an average of 4.8 features, approximately an **80% reduction**. The selected-feature model showed higher mean accuracy, recall, and F1-score in this experiment. These differences are reported as tendencies; **statistical significance was not tested**.

### Visual Comparison

![Nested 5-Fold Evaluation](assets/nested_cv_comparison.svg)

*Figure: Mean accuracy, recall, and F1-score ± standard deviation across five outer folds. BABC reduces the average number of selected features from 25 to 4.8.*

### Features most consistently selected

| Feature | Number of outer folds selected |
|---|---:|
| `sg` | 5 / 5 |
| `hemo` | 5 / 5 |
| `al` | 4 / 5 |
| `sod` | 4 / 5 |

These frequencies describe the feature masks selected in this experiment; they should not be interpreted as a clinical ranking or as a diagnostic recommendation.

### Single-split experiment

The 80:20 experiment is included as an additional analysis, not as the primary result. On its 40-record test set, the baseline achieved 0.975 accuracy, while the selected four-feature run achieved 0.925. The report discusses the sensitivity of this estimate to individual test records and therefore prioritizes the nested 5-fold evaluation.

## Additional Notebook Analyses

The notebook also includes:

- Fitness convergence across iterations and feature-selection frequency plots.
- Fold-by-fold accuracy comparison between the baseline and selected feature sets.
- An exploratory Information Gain comparison using the same number of features per fold.
- Sensitivity checks for different feature-reduction weights in the fitness function.
- Spearman correlations among `hemo`, `pcv`, and `rbcc`.

These are supplementary analyses; the nested 5-fold Binary ABC comparison above is the main reported experiment.

## Limitations and Reproducibility Notes

- The dataset is small (200 records), so the reported estimates may vary with the split and random seed.
- No formal statistical significance test was conducted.
- The value `k = 3` was selected in the separate 80:20 training experiment and then reused in the nested evaluation; it was not re-selected independently inside each outer fold.
- The ordinal category mapping is constructed from the full feature columns before cross-validation. It does not use the target labels, but a stricter evaluation would learn preprocessing rules within each training fold.
- In the current nested-CV code, Min-Max scaling is fitted on the outer training partition before the inner 5-fold search. For a stricter inner-loop evaluation, place the scaler inside a scikit-learn `Pipeline` evaluated by the inner cross-validation, so each inner validation fold is transformed using only its corresponding inner-training fold.
- This is an academic machine-learning experiment, **not a medical diagnostic tool**.

## Running the Notebook

1. Clone or download this repository.
2. Install the dependencies listed in `requirements.txt`.
3. Download `ckd-dataset-v2.csv` from the UCI source and place it in the notebook's working directory.
4. Open the notebook and run the cells in order.

The notebook currently expects the dataset filename to be exactly `ckd-dataset-v2.csv`.

## Tools and Libraries

- Python
- pandas
- NumPy
- scikit-learn
- Matplotlib
- SciPy
- Jupyter Notebook / Google Colab

## References

- Islam, M., & Akter, S. (2020). *Risk Factor Prediction of Chronic Kidney Disease* [Dataset]. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/857/risk+factor+prediction+of+chronic+kidney+disease
- Islam, M. A., Akter, S., Hossen, M. S., Keya, S. A., Tisha, S. A., & Hossain, S. (2020). Risk factor prediction of chronic kidney disease based on machine learning algorithms. *2020 3rd International Conference on Intelligent Sustainable Systems (ICISS)*, 952–957. https://doi.org/10.1109/ICISS49785.2020.9315878
- Hancer, E., Xue, B., Karaboga, D., & Zhang, M. (2015). A binary ABC algorithm based on advanced similarity scheme for feature selection. *Applied Soft Computing, 36*, 334–348. https://doi.org/10.1016/j.asoc.2015.07.023
- Cover, T. M., & Hart, P. E. (1967). Nearest neighbor pattern classification. *IEEE Transactions on Information Theory, 13*(1), 21–27. https://doi.org/10.1109/TIT.1967.1053964

---

**Course:** Swarm Intelligence  
**Institution:** Institut Teknologi Sumatera  
**Academic year:** 2026
