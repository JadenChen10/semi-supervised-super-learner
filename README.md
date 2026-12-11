# Semi-Supervised Super Learner for Health Risk Prediction

Label unlabeled patient data with clustering, train a stacked ensemble on those labels, then reuse the same pipeline on two labeled clinical datasets with class imbalance.

![Pipeline](assets/pipeline.png)

![Results across three datasets](assets/results.png)

| | |
|---|---|
| **87.1%** test accuracy on the diabetes data (labels from K-means) | **1,440** hyperparameter combinations tuned with 5-fold CV |
| **3** datasets through one reusable pipeline | **SMOTE + macro-F1** for imbalanced targets, applied inside CV |

## Notebooks

| Notebook | Data | What it shows |
|---|---|---|
| [`1_diabetes_super_learner`](notebooks/1_diabetes_super_learner.ipynb) | 733 patients, 7 features, up to 190 missing values per column, no labels | IQR outliers → median imputation → K-means labels → PCA → stacking (Naive Bayes + MLP + KNN → decision tree) with grid search |
| [`2_aids_infection_transfer`](notebooks/2_aids_infection_transfer.ipynb) | 2,139 trial participants, 22 features | One-hot encoding of coded categories (`trt`, `strat`), scaling only continuous features, SMOTE in an `imblearn` pipeline |
| [`3_heart_disease_transfer`](notebooks/3_heart_disease_transfer.ipynb) | 2,927 patients, 15% positive | Grid search on **macro-F1** instead of accuracy, because the minority class is what matters |

**Reading the results honestly:** the diabetes score measures agreement with the cluster-generated labels, not with a clinical diagnosis. On the labeled datasets, accuracy stays above 70% but F1 on the positive class falls as positives get rarer (0.44 and 0.26). That gap is the reason for SMOTE and F1-based tuning, and it is where a next iteration (class weights, threshold tuning, gradient boosting) would start.

The notebooks keep their outputs, so results are visible on GitHub without running anything. The heart-disease CSV is not included; the other two datasets are in [`data/`](data/).

## More coursework from the same course

| Topic | Method | Result |
|---|---|---|
| [Feature selection](coursework/01-feature-selection/) | Forward wrapper search (KNN, 5-fold stratified CV) vs. PCA (3 components) vs. LDA (2 components) | 86.7% / 80.9% / 86.2% accuracy (KNN, on the training set) |
| [Probabilistic models](coursework/02-probabilistic-models/) | Bernoulli Naive Bayes; Markov chain transition matrix, stationary distribution and **Viterbi decoding written from scratch in NumPy** | 92.3% NB test accuracy on antimicrobial-resistance data |
| [SVM kernels](coursework/03-svm-kernels/) | Linear vs. RBF SVM in scaled pipelines on non-linear data | 84% → 94% test accuracy with RBF |
| [Ensembles](coursework/04-ensembles/) | Random forest vs. AdaBoost, 3 vs. 50 estimators, 5-fold CV on weather data | AdaBoost wins with 3 trees (86.0% vs 81.5%), random forest with 50 (85.2% vs 81.5%) |

---

**Stack:** Python · pandas · scikit-learn · imbalanced-learn · NumPy
**Course:** INFO 6105 (Data Science), Northeastern University · Team project with Jun Zhai and Huiling Fu; I built the three notebooks above.
