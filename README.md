# 🌸 LDA — Iris Flower Classification

> **Linear Discriminant Analysis applied to the corrected Fisher Iris Dataset**
> `bezdekIris.data` · Python · scikit-learn

---

## 📋 Table of Contents

1. [Project Overview](#1-project-overview)
2. [Dataset](#2-dataset)
3. [Libraries & Tools](#3-libraries--tools)
4. [Methodology](#4-methodology)
5. [Results](#5-results)
6. [LDA Discriminant Analysis](#6-lda-discriminant-analysis)
7. [Visualizations](#7-visualizations)
8. [Custom Predictions](#8-custom-predictions)
9. [How to Run](#9-how-to-run)
10. [Conclusion](#10-conclusion)

---

## 1. Project Overview

This project applies **Linear Discriminant Analysis (LDA)** to classify iris flower species based on physical measurements. LDA is a supervised machine learning technique that finds the linear combinations of features which best separate multiple classes — making it both a **dimensionality reduction** and a **classification** tool.

**Goal:** Predict whether a flower is *Iris-setosa*, *Iris-versicolor*, or *Iris-virginica* using four petal and sepal measurements.

---

## 2. Dataset

### Source

| Property | Value |
|---|---|
| File | `bezdekIris.data` |
| Origin | UCI Machine Learning Repository |
| Creator | R.A. Fisher (1936) |
| Samples | 150 |
| Features | 4 numeric |
| Classes | 3 (50 samples each) |
| Missing Values | None |

### Why `bezdekIris.data` and not `iris.data`?

Both files exist in the UCI repository. They differ in **only 2 rows**:

- **Row 35** — `iris.data` has an incorrect value in the 4th feature
- **Row 38** — `iris.data` has incorrect values in the 2nd and 3rd features

`bezdekIris.data` is the **corrected version**, fixed to match Fisher's original 1936 paper. It is the more accurate and reliable file to use.

### Features (Attributes)

| # | Feature | Unit | Correlation with Class |
|---|---|---|---|
| 1 | `sepal_length` | cm | 0.7826 |
| 2 | `sepal_width` | cm | -0.4194 |
| 3 | `petal_length` | cm | **0.9490** ← strong |
| 4 | `petal_width` | cm | **0.9565** ← strong |

### Class Distribution

```
Iris-setosa      ██████████  50 samples (33.3%)
Iris-versicolor  ██████████  50 samples (33.3%)
Iris-virginica   ██████████  50 samples (33.3%)
```

### Dataset Preview

```
sepal_length  sepal_width  petal_length  petal_width      species
         5.1          3.5           1.4          0.2  Iris-setosa
         4.9          3.0           1.4          0.2  Iris-setosa
         4.7          3.2           1.3          0.2  Iris-setosa
         4.6          3.1           1.5          0.2  Iris-setosa
         5.0          3.6           1.4          0.2  Iris-setosa
```

---

## 3. Libraries & Tools

| Library | Module | Purpose |
|---|---|---|
| `numpy` | `numpy` | Numerical arrays and math operations |
| `pandas` | `pandas` | Load CSV, DataFrame preview, label encoding |
| `scikit-learn` | `LinearDiscriminantAnalysis` | Core LDA model — fit, transform, predict |
| `scikit-learn` | `train_test_split` | Split data: 80% train / 20% test |
| `scikit-learn` | `StratifiedKFold` | 5-fold CV maintaining class balance |
| `scikit-learn` | `cross_val_score` | Evaluate model across multiple folds |
| `scikit-learn` | `accuracy_score` | Overall classification accuracy |
| `scikit-learn` | `classification_report` | Per-class precision, recall, F1-score |
| `scikit-learn` | `confusion_matrix` | Matrix of correct vs incorrect predictions |
| `matplotlib` | `pyplot` | Generate all result plots |

---

## 4. Methodology

### What is LDA?

Linear Discriminant Analysis finds **projection axes (discriminants)** that:
- **Maximize** the distance between class means (between-class scatter)
- **Minimize** the spread of samples within each class (within-class scatter)

This is formulated as finding the eigenvectors of the matrix **SW⁻¹ · SB**, where:
- **SB** = Between-class scatter matrix
- **SW** = Within-class scatter matrix

For *K* classes and *d* features, LDA produces at most **K−1** discriminant axes. For the Iris dataset (3 classes), this gives **2 discriminants (LD1, LD2)**.

### Pipeline

```
bezdekIris.data
      │
      ▼
 Load with pandas ──► Encode labels (setosa=0, versicolor=1, virginica=2)
      │
      ▼
 Train/Test Split ──► 80% train (120 samples) | 20% test (30 samples)
      │                        stratified by class
      ▼
  Fit LDA on training data
      │
      ▼
 Predict on test set ──► Accuracy, Classification Report, Confusion Matrix
      │
      ▼
 5-Fold Cross-Validation on full dataset ──► Mean ± Std accuracy
      │
      ▼
 LDA transform (full data) ──► 2D projection, explained variance, scalings
      │
      ▼
 Generate plots ──► iris_lda_plots.png
```

---

## 5. Results

### Model Performance

| Metric | Score |
|---|---|
| **Test Accuracy** | **100.00%** (30/30 correct) |
| **CV Accuracy (5-fold)** | **97.33% ± 3.89%** |

> The **cross-validation score** is the more reliable indicator — it tests across 5 different splits and averages the result, reducing the chance of lucky test set splits.

### Classification Report

```
                 precision    recall  f1-score   support

    Iris-setosa       1.00      1.00      1.00        10
Iris-versicolor       1.00      1.00      1.00        10
 Iris-virginica       1.00      1.00      1.00        10

       accuracy                           1.00        30
      macro avg       1.00      1.00      1.00        30
   weighted avg       1.00      1.00      1.00        30
```

| Metric | Definition |
|---|---|
| **Precision** | Of all flowers predicted as class X, how many were actually X |
| **Recall** | Of all actual class X flowers, how many did the model correctly find |
| **F1-Score** | Harmonic mean of precision and recall — 1.00 is perfect |
| **Support** | Number of actual samples in each class in the test set |

### Confusion Matrix

```
              setosa   versicolor   virginica
   setosa        10            0           0   ✅
versicolor         0           10           0   ✅
 virginica         0            0          10   ✅
```

**Zero misclassifications.** Every flower in the test set was predicted correctly.

---

## 6. LDA Discriminant Analysis

### Explained Variance

| Discriminant | Variance Explained |
|---|---|
| **LD1** | **99.12%** |
| **LD2** | 0.88% |

A single linear combination of the four features (**LD1**) captures almost all the information needed to separate the three species. LD2 contributes less than 1%.

### LD Coefficients (Scalings)

These show how much each original feature contributes to each discriminant axis:

| Feature | LD1 | LD2 |
|---|---|---|
| `sepal_length` | 0.8294 | -0.0241 |
| `sepal_width` | 1.5345 | -2.1645 |
| **`petal_length`** | **-2.2012** | 0.9319 |
| **`petal_width`** | **-2.8105** | -2.8392 |

> `petal_length` and `petal_width` dominate **LD1** with the largest absolute coefficients — confirming they are the most powerful features for class separation.

### Class Means

| Class | sepal_length | sepal_width | petal_length | petal_width |
|---|---|---|---|---|
| Iris-setosa | 5.006 | 3.428 | 1.462 | 0.246 |
| Iris-versicolor | 5.936 | 2.770 | 4.260 | 1.326 |
| Iris-virginica | 6.588 | 2.974 | 5.552 | 2.026 |

The petal features grow significantly and consistently across the three species, which is why LDA easily separates them.

---

## 7. Visualizations

Running the script generates **`iris_lda_plots.png`** with three panels:

| Plot | Description |
|---|---|
| **LDA 2D Projection** | All 150 samples projected onto LD1 & LD2. Three species form clearly separated, non-overlapping clusters |
| **Confusion Matrix** | Colour-coded actual vs predicted grid. All diagonal values = 10 (perfect) |
| **5-Fold CV Scores** | Bar chart of per-fold accuracy with dashed mean line at 97.33% |

---

## 8. Custom Predictions

The trained model can classify any new flower from its four measurements:

```python
samples = [
    [5.1, 3.5, 1.4, 0.2],   # → Iris-setosa     (100.0%)
    [6.0, 2.7, 5.1, 1.6],   # → Iris-virginica  (83.6%)
    [6.9, 3.1, 5.4, 2.1],   # → Iris-virginica  (99.9%)
]
```

| Input | Predicted | setosa | versicolor | virginica |
|---|---|---|---|---|
| [5.1, 3.5, 1.4, 0.2] | **Iris-setosa** | 100.0% | 0.0% | 0.0% |
| [6.0, 2.7, 5.1, 1.6] | **Iris-virginica** | 0.0% | 16.4% | 83.6% |
| [6.9, 3.1, 5.4, 2.1] | **Iris-virginica** | 0.0% | 0.1% | 99.9% |

---

## 9. How to Run

### Requirements

```bash
pip install numpy pandas scikit-learn matplotlib
```

### Setup

Place `bezdekIris.data` in the **same folder** as `iris_lda.py`, then run:

```bash
python3 iris_lda.py
```

### Output

```
iris_lda.py          ← main script
bezdekIris.data      ← dataset (place here)
iris_lda_plots.png   ← generated after running
```

---

## 10. Conclusion

LDA is an ideal algorithm for the Iris classification problem. The four features — especially **petal length** and **petal width** — create strong linear boundaries between species that LDA exploits directly.

### Key Takeaways

| Finding | Detail |
|---|---|
| ✅ Perfect test accuracy | 100% on the 30-sample held-out test set |
| ✅ Strong generalization | 97.33% average across 5-fold cross-validation |
| ✅ Extreme compression | LD1 alone captures 99.12% of between-class variance |
| ✅ Best features | `petal_length` and `petal_width` drive class separation |
| ✅ Clean data | `bezdekIris.data` used over the erroneous `iris.data` |

> **Honest caveat:** The Iris dataset is small (150 samples) and clean. In messier real-world datasets, performance would typically be lower. For this classic benchmark, however, the model performs at the theoretical maximum.

---

*Generated with Python · scikit-learn · LinearDiscriminantAnalysis · bezdekIris.data*
