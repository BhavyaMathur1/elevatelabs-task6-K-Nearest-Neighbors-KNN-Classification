# Task 6: K-Nearest Neighbors (KNN) Classification

**Author: BhavyaMathur1**

## Objective
Understand and implement KNN for classification using the **Iris Dataset**.

## Tools Used
- Python 3
- Scikit-learn
- Pandas
- Matplotlib / Seaborn

---

## What I Did

### 1. Dataset
- Used the classic **Iris Dataset** (150 samples, 4 features, 3 classes)
- Classes: *Setosa*, *Versicolor*, *Virginica*
- No missing values found

### 2. Feature Normalization
- Applied `StandardScaler` from sklearn to normalize all 4 features
- Normalization is critical for KNN because it uses distance metrics; unscaled features bias results toward larger-magnitude columns

### 3. KNN Model
- Split data: **80% train / 20% test** (stratified)
- Tested K values from **1 to 20**
- Best K found: **K = 1**
- Test Accuracy achieved: **96.67%**

### 4. Evaluation
- **Accuracy Score**: 96.67%
- **Confusion Matrix**: Only 1 misclassification (virginica predicted as versicolor)
- **Classification Report**: Precision, Recall, F1-Score all ≥ 0.95

### 5. Visualizations
| File | Description |
|------|-------------|
| `k_vs_accuracy.png` | Train vs Test accuracy for K = 1–20 |
| `confusion_matrix.png` | Heatmap of predictions vs actuals |
| `decision_boundary.png` | 2D decision boundary using petal features |
| `feature_distribution.png` | Histogram of all 4 features by species |

---

## Results

| Metric | Value |
|--------|-------|
| Best K | 1 |
| Test Accuracy | 96.67% |
| Train Accuracy | 100% |

---

## Interview Questions & Answers

**1. How does KNN work?**  
KNN stores all training data. For a new point, it finds the K nearest neighbors (by distance) and assigns the majority class.

**2. How do you choose the right K?**  
Plot train/test accuracy for different K values and pick the K with the best test accuracy. Odd K values avoid ties.

**3. Why is normalization important in KNN?**  
KNN uses distance (e.g., Euclidean). Features with larger ranges dominate the distance calculation. Normalization puts all features on equal footing.

**4. What is the time complexity of KNN?**  
- Training: O(1) — no explicit training  
- Prediction: O(n × d) per query, where n = samples, d = features

**5. Pros and Cons of KNN?**  
- ✅ Simple, no training time, naturally multi-class  
- ❌ Slow at prediction, sensitive to irrelevant features, high memory usage

**6. Is KNN sensitive to noise?**  
Yes, especially with small K. Noisy/outlier points can easily become a neighbor and skew predictions.

**7. How does KNN handle multi-class problems?**  
Naturally — it uses majority vote among K neighbors across all classes. No modification needed.

**8. What's the role of distance metrics?**  
The metric defines "closeness." Euclidean is default; Manhattan, Minkowski, or cosine can be used based on data shape.

---

## How to Run

```bash
pip install scikit-learn pandas matplotlib seaborn
python knn_classification.py
```
