# ============================================================
#   Linear Discriminant Analysis — Iris Classification
#   Dataset: bezdekIris.data (corrected Fisher Iris dataset)
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# ── 1. Load Data ────────────────────────────────────────────
col_names = ["sepal_length", "sepal_width", "petal_length", "petal_width", "species"]
df = pd.read_csv("iris/bezdekIris.data", header=None, names=col_names)

class_labels = sorted(df["species"].unique())        # alphabetical
label_map    = {name: i for i, name in enumerate(class_labels)}
df["label"]  = df["species"].map(label_map)

X = df[["sepal_length", "sepal_width", "petal_length", "petal_width"]].values
y = df["label"].values

print("=" * 60)
print("       LDA — Iris Flower Classification")
print("       Source: bezdekIris.data (corrected)")
print("=" * 60)
print(f"\nSamples       : {X.shape[0]}")
print(f"Features      : {X.shape[1]}")
print(f"Classes       : {class_labels}")
print(f"Class balance : { {class_labels[i]: int(np.sum(y==i)) for i in range(3)} }")

print("\n  Dataset preview (first 5 rows)")
print("─" * 60)
print(df.head().to_string(index=False))

# ── 2. Train / Test Split ───────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain samples : {len(X_train)}")
print(f"Test  samples : {len(X_test)}")

# ── 3. Fit LDA ──────────────────────────────────────────────
lda = LinearDiscriminantAnalysis()
lda.fit(X_train, y_train)

# ── 4. Predictions & Metrics ────────────────────────────────
y_pred = lda.predict(X_test)
acc    = accuracy_score(y_test, y_pred)

print("\n" + "─" * 60)
print("  MODEL PERFORMANCE")
print("─" * 60)
print(f"  Test Accuracy : {acc * 100:.2f}%")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(lda, X, y, cv=cv)
print(f"  CV Accuracy   : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}  (5-fold)")

print("\n  Classification Report")
print("─" * 60)
print(classification_report(y_test, y_pred, target_names=class_labels))

cm = confusion_matrix(y_test, y_pred)
short = ["setosa", "versicolor", "virginica"]
print("  Confusion Matrix")
print("─" * 60)
print("              " + "  ".join(f"{n:>12}" for n in short))
for i, row in enumerate(cm):
    print(f"  {short[i]:>12}  " + "  ".join(f"{v:>12}" for v in row))

# ── 5. LDA Projection & Explained Variance ──────────────────
lda_full = LinearDiscriminantAnalysis()
X_lda    = lda_full.fit_transform(X, y)
ev       = lda_full.explained_variance_ratio_

print("\n" + "─" * 60)
print("  LDA DISCRIMINANT ANALYSIS")
print("─" * 60)
print(f"  Discriminants : {X_lda.shape[1]}")
for i, v in enumerate(ev):
    print(f"  LD{i+1} explains  : {v*100:.2f}% of between-class variance")

feat_names = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
print("\n  LD Coefficients (scalings)")
print(f"  {'Feature':<16} {'LD1':>8} {'LD2':>8}")
print("  " + "-" * 34)
for feat, c1, c2 in zip(feat_names, lda_full.scalings_[:,0], lda_full.scalings_[:,1]):
    print(f"  {feat:<16} {c1:>8.4f} {c2:>8.4f}")

print("\n  Class Means")
print(f"  {'Class':<20} " + "  ".join(f"{f:>14}" for f in feat_names))
print("  " + "-" * 80)
for i, name in enumerate(class_labels):
    vals = "  ".join(f"{v:>14.3f}" for v in lda_full.means_[i])
    print(f"  {name:<20} {vals}")

# ── 6. Custom Predictions ────────────────────────────────────
print("\n" + "─" * 60)
print("  CUSTOM PREDICTION EXAMPLE")
print("─" * 60)
samples = [
    [5.1, 3.5, 1.4, 0.2],
    [6.0, 2.7, 5.1, 1.6],
    [6.9, 3.1, 5.4, 2.1],
]
for s in samples:
    pred  = lda.predict([s])[0]
    proba = lda.predict_proba([s])[0]
    conf  = {class_labels[i]: f"{p*100:.1f}%" for i, p in enumerate(proba)}
    print(f"  Input {s}")
    print(f"  → Predicted : {class_labels[pred]}")
    print(f"  → Confidence: {conf}")
    print()

# ── 7. Plots ─────────────────────────────────────────────────
colors  = ["#4FC3F7", "#81C784", "#FFB74D"]
markers = ["o", "s", "^"]
BG, PANEL, SPINE = "#0F1117", "#1A1D27", "#2E3147"

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.patch.set_facecolor(BG)
for ax in axes:
    ax.set_facecolor(PANEL)
    for sp in ax.spines.values(): sp.set_color(SPINE)
    ax.tick_params(colors="#888899")

# Plot 1 — LDA 2D Projection
ax = axes[0]
for i, (cls, col, mk) in enumerate(zip(class_labels, colors, markers)):
    mask = y == i
    ax.scatter(X_lda[mask, 0], X_lda[mask, 1], c=col, marker=mk,
               s=65, alpha=0.80, edgecolors="none",
               label=cls.replace("Iris-", ""))
ax.set_xlabel("LD1", color="#AAAACC"); ax.set_ylabel("LD2", color="#AAAACC")
ax.set_title("LDA 2D Projection", color="white", fontsize=13, pad=10)
ax.legend(facecolor=PANEL, edgecolor=SPINE, labelcolor="white", fontsize=9)
ax.text(0.97, 0.04, f"LD1: {ev[0]*100:.1f}%  LD2: {ev[1]*100:.1f}%",
        transform=ax.transAxes, ha="right", color="#888899", fontsize=8)

# Plot 2 — Confusion Matrix
ax = axes[1]
ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(3)); ax.set_yticks(range(3))
ax.set_xticklabels(short, color="white", fontsize=9)
ax.set_yticklabels(short, color="white", fontsize=9)
ax.set_xlabel("Predicted", color="#AAAACC"); ax.set_ylabel("Actual", color="#AAAACC")
ax.set_title("Confusion Matrix", color="white", fontsize=13, pad=10)
for i in range(3):
    for j in range(3):
        ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                color="white" if cm[i,j] < cm.max()*0.6 else "#111",
                fontsize=18, fontweight="bold")

# Plot 3 — CV Scores
ax = axes[2]
bar_colors = ["#4FC3F7" if s >= cv_scores.mean() else "#5C6BC0" for s in cv_scores]
bars = ax.bar(range(1, 6), cv_scores*100, color=bar_colors, width=0.55, edgecolor="none")
ax.axhline(cv_scores.mean()*100, color="#FFB74D", linewidth=1.5,
           linestyle="--", label=f"Mean: {cv_scores.mean()*100:.2f}%")
ax.set_xlabel("Fold", color="#AAAACC"); ax.set_ylabel("Accuracy (%)", color="#AAAACC")
ax.set_title("5-Fold Cross-Validation", color="white", fontsize=13, pad=10)
ax.set_ylim(88, 101); ax.set_xticks(range(1, 6))
ax.legend(facecolor=PANEL, edgecolor=SPINE, labelcolor="white", fontsize=9)
for bar, val in zip(bars, cv_scores):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.1,
            f"{val*100:.1f}%", ha="center", va="bottom", color="white", fontsize=8)

plt.suptitle("LDA — Iris Classification  |  bezdekIris.data (corrected)",
             color="white", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("iris_lda_plots.png", dpi=150, bbox_inches="tight", facecolor=BG)
plt.close()
print("  Plots saved → iris_lda_plots.png")
print("=" * 60)