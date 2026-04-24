# ============================================================
# LOAN APPROVAL PREDICTION — MACHINE LEARNING PROJECT
# Beginner-friendly step-by-step script
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             classification_report, roc_curve, auc)

# ── Setup ────────────────────────────────────────────────────
sns.set_theme(style="whitegrid")
os.makedirs("outputs", exist_ok=True)

print("=" * 55)
print("  STEP 1: LOADING THE DATA")
print("=" * 55)
df = pd.read_csv("loan_data.csv")
print(df.to_string())
print(f"\nShape: {df.shape[0]} rows, {df.shape[1]} columns")


# ── Step 2: Inspect ──────────────────────────────────────────
print("\n" + "=" * 55)
print("  STEP 2: INSPECTING THE DATA")
print("=" * 55)
print("\n--- Missing Values ---")
print(df.isnull().sum())
print("\n--- Approval Rate ---")
print(df["Approved"].value_counts())
print(f"Approval %: {df['Approved'].mean()*100:.1f}%")


# ── Step 3: Clean ────────────────────────────────────────────
print("\n" + "=" * 55)
print("  STEP 3: CLEANING THE DATA")
print("=" * 55)

# Fill missing values with median
for col in ["Age", "Income", "CreditScore"]:
    median_val = df[col].median()
    df[col] = df[col].fillna(median_val)
    print(f"✓ Filled missing {col} with median ({median_val})")

# Drop ID column (not useful for prediction)
df = df.drop(columns=["LoanID"])
print("✓ Dropped LoanID column")

print("\n--- Cleaned Data ---")
print(df.to_string(index=False))


# ── Step 4: Prepare for ML ───────────────────────────────────
print("\n" + "=" * 55)
print("  STEP 4: PREPARING DATA FOR MACHINE LEARNING")
print("=" * 55)

# Split features and target
X = df.drop(columns=["Approved"])
y = df["Approved"]
print(f"✓ Features (X): {list(X.columns)}")
print(f"✓ Target  (y): Approved (0=No, 1=Yes)")

# Train/test split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=1)
print(f"✓ Training samples: {len(X_train)}")
print(f"✓ Testing  samples: {len(X_test)}")

# Scale features
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)
print("✓ Features scaled with StandardScaler")


# ── Step 5: Train Models ─────────────────────────────────────
print("\n" + "=" * 55)
print("  STEP 5: TRAINING 3 MODELS")
print("=" * 55)

models = {
    "Logistic Regression": LogisticRegression(random_state=42),
    "Decision Tree":       DecisionTreeClassifier(max_depth=4, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
}

results = {}
for name, model in models.items():
    if name == "Logistic Regression":
        model.fit(X_train_sc, y_train)
        y_pred = model.predict(X_test_sc)
        y_prob = model.predict_proba(X_test_sc)[:, 1]
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    cm  = confusion_matrix(y_test, y_pred)
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    results[name] = {
        "model": model, "y_pred": y_pred, "y_prob": y_prob,
        "accuracy": acc, "cm": cm, "fpr": fpr,
        "tpr": tpr, "auc": roc_auc
    }
    print(f"\n✓ {name}")
    print(f"  Accuracy : {acc*100:.1f}%")
    print(f"  ROC AUC  : {roc_auc:.2f}")
print(f"  Report:\n{classification_report(y_test, y_pred, labels=[0,1], target_names=['Denied','Approved'], zero_division=0)}")

# ── Step 6: Visualize ────────────────────────────────────────
print("\n" + "=" * 55)
print("  STEP 6: CREATING DASHBOARD")
print("=" * 55)

fig = plt.figure(figsize=(18, 14))
fig.suptitle(" Loan Approval ML Dashboard", fontsize=22,
             fontweight="bold", y=0.98)
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.55, wspace=0.35)

colors_list = ["#74b9ff", "#55efc4", "#fd79a8"]
model_names = list(results.keys())

# Charts 1-3 — Confusion Matrices
for i, name in enumerate(model_names):
    ax = fig.add_subplot(gs[0, i])
    cm = results[name]["cm"]
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Denied", "Approved"],
                yticklabels=["Denied", "Approved"],
                linewidths=1, linecolor="white", cbar=False)
    ax.set_title(f"{name}\nAcc: {results[name]['accuracy']*100:.1f}%",
                 fontweight="bold", fontsize=10)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

# Chart 4 — ROC Curves (all 3 models)
ax4 = fig.add_subplot(gs[1, 0:2])
for i, name in enumerate(model_names):
    ax4.plot(results[name]["fpr"], results[name]["tpr"],
             color=colors_list[i], linewidth=2.5,
             label=f"{name} (AUC = {results[name]['auc']:.2f})")
ax4.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5, label="Random Guess")
ax4.fill_between([0, 1], [0, 1], alpha=0.05, color="gray")
ax4.set_title("ROC Curves — All Models", fontweight="bold", fontsize=12)
ax4.set_xlabel("False Positive Rate")
ax4.set_ylabel("True Positive Rate")
ax4.legend(fontsize=9)

# Chart 5 — Model Accuracy Comparison
ax5 = fig.add_subplot(gs[1, 2])
accs = [results[n]["accuracy"] * 100 for n in model_names]
bars = ax5.bar(["LR", "DT", "RF"], accs,
               color=colors_list, edgecolor="white", linewidth=0.8)
for bar, acc in zip(bars, accs):
    ax5.text(bar.get_x() + bar.get_width() / 2,
             bar.get_height() + 0.5,
             f"{acc:.1f}%",
             ha="center", va="bottom", fontsize=10, fontweight="bold")
ax5.set_title("Model Accuracy", fontweight="bold")
ax5.set_ylabel("Accuracy (%)")
ax5.set_ylim(0, 115)

# Chart 6 — Feature Importance (Random Forest)
ax6 = fig.add_subplot(gs[2, 0:2])
rf_model = results["Random Forest"]["model"]
importances = pd.Series(rf_model.feature_importances_, index=X.columns)
importances = importances.sort_values(ascending=True)
colors_imp = ["#fdcb6e" if v < importances.median()
              else "#6c5ce7" for v in importances]
bars6 = ax6.barh(importances.index, importances.values,
                 color=colors_imp, edgecolor="white")
ax6.set_title("Feature Importance (Random Forest)", fontweight="bold")
ax6.set_xlabel("Importance Score")
for bar in bars6:
    ax6.text(bar.get_width() + 0.001,
             bar.get_y() + bar.get_height() / 2,
             f"{bar.get_width():.3f}",
             va="center", fontsize=8)

# Chart 7 — Approval Rate by Credit Score bucket
ax7 = fig.add_subplot(gs[2, 2])
df["CreditBucket"] = pd.cut(df["CreditScore"],
                             bins=[500, 580, 640, 700, 800],
                             labels=["500-580", "581-640", "641-700", "701-800"])
approval_by_credit = df.groupby("CreditBucket", observed=True)["Approved"].mean() * 100
ax7.bar(approval_by_credit.index, approval_by_credit.values,
        color=sns.color_palette("coolwarm"), edgecolor="white")
ax7.set_title("Approval Rate by Credit Score", fontweight="bold")
ax7.set_xlabel("Credit Score Range")
ax7.set_ylabel("Approval Rate (%)")
ax7.set_ylim(0, 115)
for i, v in enumerate(approval_by_credit.values):
    ax7.text(i, v + 2, f"{v:.0f}%",
             ha="center", fontweight="bold", fontsize=9)

# Save
output_path = "outputs/loan_ml_dashboard.png"
plt.savefig(output_path, dpi=150, bbox_inches="tight",
            facecolor="white", edgecolor="none")
print(f"\n Dashboard saved → {output_path}")
plt.show()

print("\n Project complete!")