# ============================================================
# Task 6: K-Nearest Neighbors (KNN) Classification
# Dataset: Iris Dataset
# Tools: Scikit-learn, Pandas, Matplotlib
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix,
    classification_report, ConfusionMatrixDisplay
)
import warnings
warnings.filterwarnings('ignore')

# ── 1. Load & Explore Dataset ────────────────────────────────
print("=" * 55)
print("       KNN Classification on Iris Dataset")
print("=" * 55)

iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)

print("\n📊 Dataset Overview:")
print(df.head())
print(f"\nShape: {df.shape}")
print(f"\nClass Distribution:\n{df['species'].value_counts()}")
print(f"\nMissing Values: {df.isnull().sum().sum()}")

# ── 2. Feature & Label Split ─────────────────────────────────
X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── 3. Normalize Features ────────────────────────────────────
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

print("\n✅ Features normalized using StandardScaler.")

# ── 4. Find Best K via Accuracy Plot ─────────────────────────
k_range = range(1, 21)
train_accuracies, test_accuracies = [], []

for k in k_range:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train_scaled, y_train)
    train_accuracies.append(accuracy_score(y_train, knn.predict(X_train_scaled)))
    test_accuracies.append(accuracy_score(y_test,  knn.predict(X_test_scaled)))

best_k = k_range[np.argmax(test_accuracies)]
print(f"\n🏆 Best K = {best_k}  (Test Accuracy = {max(test_accuracies)*100:.2f}%)")

# ── 5. Train Final Model with Best K ─────────────────────────
knn_best = KNeighborsClassifier(n_neighbors=best_k)
knn_best.fit(X_train_scaled, y_train)
y_pred = knn_best.predict(X_test_scaled)

print("\n📋 Classification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

# ============================================================
#  FIGURE 1 – K vs Accuracy
# ============================================================
fig1, ax1 = plt.subplots(figsize=(9, 5))
ax1.plot(k_range, [a*100 for a in train_accuracies],
         'o-', color='steelblue', label='Train Accuracy', linewidth=2)
ax1.plot(k_range, [a*100 for a in test_accuracies],
         's-', color='coral',     label='Test Accuracy',  linewidth=2)
ax1.axvline(best_k, color='green', linestyle='--', linewidth=1.5,
            label=f'Best K = {best_k}')
ax1.set_xlabel('Number of Neighbors (K)', fontsize=12)
ax1.set_ylabel('Accuracy (%)', fontsize=12)
ax1.set_title('K vs Accuracy – KNN on Iris Dataset', fontsize=14, fontweight='bold')
ax1.legend(fontsize=11)
ax1.grid(True, alpha=0.3)
ax1.set_xticks(list(k_range))
plt.tight_layout()
plt.savefig('k_vs_accuracy.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n✅ Saved: k_vs_accuracy.png")

# ============================================================
#  FIGURE 2 – Confusion Matrix
# ============================================================
fig2, ax2 = plt.subplots(figsize=(7, 5))
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                               display_labels=iris.target_names)
disp.plot(ax=ax2, colorbar=False, cmap='Blues')
ax2.set_title(f'Confusion Matrix (K={best_k})', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Saved: confusion_matrix.png")

# ============================================================
#  FIGURE 3 – Decision Boundary (2 features: petal l & w)
# ============================================================
feat_idx = [2, 3]   # petal length, petal width  (most discriminating)
feat_names = [iris.feature_names[i] for i in feat_idx]

X2 = iris.data[:, feat_idx]
X2_train, X2_test, y2_train, y2_test = train_test_split(
    X2, y, test_size=0.2, random_state=42, stratify=y
)
sc2 = StandardScaler()
X2_train_s = sc2.fit_transform(X2_train)
X2_test_s  = sc2.transform(X2_test)

knn2 = KNeighborsClassifier(n_neighbors=best_k)
knn2.fit(X2_train_s, y2_train)

# mesh
h = 0.02
x_min, x_max = X2_train_s[:, 0].min() - 1, X2_train_s[:, 0].max() + 1
y_min, y_max = X2_train_s[:, 1].min() - 1, X2_train_s[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                     np.arange(y_min, y_max, h))
Z = knn2.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

colors_bg  = ['#AED6F1', '#A9DFBF', '#F9E79F']
colors_pt  = ['#1A5276', '#1E8449', '#B7950B']
cmap_light = plt.cm.colors.ListedColormap(colors_bg)

fig3, ax3 = plt.subplots(figsize=(9, 6))
ax3.contourf(xx, yy, Z, cmap=cmap_light, alpha=0.6)

for cls, col in zip(range(3), colors_pt):
    mask_tr = y2_train == cls
    mask_te = y2_test  == cls
    ax3.scatter(X2_train_s[mask_tr, 0], X2_train_s[mask_tr, 1],
                color=col, edgecolors='k', s=50, marker='o', label=f'{iris.target_names[cls]} (train)')
    ax3.scatter(X2_test_s [mask_te, 0], X2_test_s [mask_te, 1],
                color=col, edgecolors='k', s=100, marker='*')

ax3.set_xlabel(f'{feat_names[0]} (scaled)', fontsize=11)
ax3.set_ylabel(f'{feat_names[1]} (scaled)', fontsize=11)
ax3.set_title(f'KNN Decision Boundary (K={best_k}) — Petal Features', fontsize=13, fontweight='bold')
ax3.legend(fontsize=9, loc='upper left')
ax3.text(0.98, 0.02, '★ = test points', transform=ax3.transAxes,
         ha='right', fontsize=9, color='gray')
plt.tight_layout()
plt.savefig('decision_boundary.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Saved: decision_boundary.png")

# ============================================================
#  FIGURE 4 – Feature Distribution (pair-plot style, 4 panels)
# ============================================================
fig4, axes = plt.subplots(2, 2, figsize=(11, 8))
axes = axes.ravel()
palette = ['#1A5276', '#1E8449', '#B7950B']

for i, feat in enumerate(iris.feature_names):
    ax = axes[i]
    for cls, col, name in zip(range(3), palette, iris.target_names):
        ax.hist(iris.data[y == cls, i], bins=15, alpha=0.6,
                color=col, label=name, edgecolor='white')
    ax.set_title(feat, fontsize=11, fontweight='bold')
    ax.set_xlabel('Value (cm)')
    ax.set_ylabel('Count')
    if i == 0:
        ax.legend(fontsize=9)

fig4.suptitle('Feature Distributions by Species — Iris Dataset',
              fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('feature_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Saved: feature_distribution.png")

print("\n🎉 All done! Best K =", best_k,
      f"| Test Accuracy = {max(test_accuracies)*100:.2f}%")
