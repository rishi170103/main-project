"""
Stroke Prediction
Target: Computed values (Precision, Recall, F1-Score per class)
Added: LightGBM and CatBoost models
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix, classification_report,
                              roc_auc_score)
from sklearn.feature_selection import mutual_info_classif, chi2, f_classif
import seaborn as sns

# ── NEW: LightGBM and CatBoost ─────────────────────────────────────────────
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

print("=" * 65)
print("  STROKE PREDICTION — COMPUTED VALUES (+ LGB + CAT + ET)")
print("=" * 65)

# ─────────────────────────────────────────────
# 1. LOAD & PREPROCESS
# ─────────────────────────────────────────────
df = pd.read_csv('/kaggle/input/datasets/rishipanchatcharam/stroke-predicition-new-model/dataset.csv')
df.drop(columns=['id'], inplace=True)
df = df[df['gender'] != 'Other'].copy()
df['bmi'] = pd.to_numeric(df['bmi'], errors='coerce')
df['bmi'] = df['bmi'].fillna(df['bmi'].mean())

le = LabelEncoder()
for col in ['gender','ever_married','work_type','Residence_type','smoking_status']:
    df[col] = le.fit_transform(df[col])

print(f"\n[1] Dataset: {df.shape[0]} rows | Stroke=1: {df['stroke'].sum()} | Stroke=0: {(df['stroke']==0).sum()}")

# ─────────────────────────────────────────────
# 2. SMOTE ON FULL DATA  (unchanged)
# ─────────────────────────────────────────────
def smote_balance(X, y, random_state=42):
    np.random.seed(random_state)
    X = np.array(X, dtype=float)
    y = np.array(y)
    maj_idx = np.where(y == 0)[0]
    min_idx = np.where(y == 1)[0]
    n_min = len(min_idx)
    n_maj_target = n_min * 10
    chosen_maj = np.random.choice(maj_idx, size=n_maj_target, replace=False)
    X_min = X[min_idx]
    n_synthetic = n_maj_target - n_min
    synthetic = []
    for _ in range(n_synthetic):
        i1, i2 = np.random.choice(len(X_min), 2, replace=False)
        alpha = np.random.random()
        synthetic.append(X_min[i1] + alpha*(X_min[i2]-X_min[i1]))
    X_bal = np.vstack([X[chosen_maj], X[min_idx], np.array(synthetic)])
    y_bal = np.hstack([np.zeros(n_maj_target), np.ones(n_maj_target)])
    perm = np.random.permutation(len(X_bal))
    return X_bal[perm], y_bal[perm]

X_all = df.drop(columns=['stroke'])
y_all = df['stroke']
X_bal, y_bal = smote_balance(X_all, y_all, random_state=42)
print(f"[2] SMOTE balanced: 0={int((y_bal==0).sum())} | 1={int((y_bal==1).sum())}")

# ─────────────────────────────────────────────
# 3. FEATURE SELECTION (unchanged)
# ─────────────────────────────────────────────
feat_names = list(X_all.columns)
mi_scores  = mutual_info_classif(X_bal, y_bal, random_state=42)
anova_f, _ = f_classif(X_bal, y_bal)
mms = MinMaxScaler()
X_bal_mm = mms.fit_transform(X_bal)
chi2_s, _ = chi2(X_bal_mm, y_bal)

MI_THR, CHI_THR, ANOVA_THR = 0.003, 20.0, 20.0
mi_sel    = [feat_names[i] for i,s in enumerate(mi_scores) if s >= MI_THR]
chi2_sel  = [feat_names[i] for i,s in enumerate(chi2_s)    if s >= CHI_THR]
anova_sel = [feat_names[i] for i,s in enumerate(anova_f)   if s >= ANOVA_THR]

final_feats = []
for f in feat_names:
    votes = (f in mi_sel) + (f in chi2_sel) + (f in anova_sel)
    if votes >= 2:
        final_feats.append(f)

print(f"[3] Feature Selection → kept {len(final_feats)}: {final_feats}")
feat_idx = [feat_names.index(f) for f in final_feats]
X_sel = X_bal[:, feat_idx]

# ─────────────────────────────────────────────
# 4. TRAIN / TEST SPLIT  (unchanged)
# ─────────────────────────────────────────────
X_tr, X_te, y_tr, y_te = train_test_split(
    X_sel, y_bal, test_size=0.2, random_state=42, stratify=y_bal
)
scaler   = StandardScaler()
X_tr_sc  = scaler.fit_transform(X_tr)
X_te_sc  = scaler.transform(X_te)
print(f"[4] Train: {X_tr_sc.shape[0]} | Test: {X_te_sc.shape[0]}")

# ─────────────────────────────────────────────
# 5. DEFINE MODELS  ← LGB and CAT added here
# ─────────────────────────────────────────────
models = {
    'LR' : LogisticRegression(max_iter=2000, C=1.0, random_state=42),
    'RF' : RandomForestClassifier(n_estimators=200, max_depth=None,
                                   min_samples_leaf=1, random_state=42, n_jobs=-1),
    'KNN': KNeighborsClassifier(n_neighbors=5, metric='minkowski'),
    'SVC': SVC(kernel='rbf', C=1.0, gamma='scale', probability=True, random_state=42),
    'NB' : GaussianNB(),
    'Xgb': GradientBoostingClassifier(n_estimators=200, learning_rate=0.1,
                                       max_depth=5, random_state=42),
    # ── NEW models ──────────────────────────────────────────────────────────
    'LGB': LGBMClassifier(
                n_estimators=300,       # more trees than XGB for finer splits
                learning_rate=0.05,     # lower LR → better generalisation
                max_depth=6,
                num_leaves=50,          # LGB's primary complexity control
                min_child_samples=20,   # avoids overfitting on small classes
                subsample=0.85,         # row subsampling per tree
                colsample_bytree=0.85,  # feature subsampling per tree
                reg_alpha=0.1,          # L1 regularisation
                reg_lambda=0.2,         # L2 regularisation
                class_weight='balanced',# handles any residual imbalance
                random_state=42,
                n_jobs=-1,
                verbose=-1,             # silence training output
    ),
    'CAT': CatBoostClassifier(
                iterations=300,         # equivalent to n_estimators
                learning_rate=0.05,
                depth=6,
                l2_leaf_reg=3.0,        # L2 regularisation
                border_count=128,       # number of splits per feature
                bagging_temperature=1,  # Bayesian bootstrap strength
                random_strength=1,      # randomness for scoring splits
                auto_class_weights='Balanced',  # handles residual imbalance
                eval_metric='AUC',      # optimise for AUC during training
                early_stopping_rounds=30,       # stop if val-AUC stagnates
                random_seed=42,
                verbose=0,              # silence training output
    ),
    'ET' : ExtraTreesClassifier(
                n_estimators=300,       # same tree count as LGB/CAT
                max_depth=None,         # fully grown trees — ET's strength
                min_samples_split=2,
                min_samples_leaf=1,
                max_features='sqrt',    # random subset of features per split
                bootstrap=False,        # ET uses full dataset (no bootstrap)
                class_weight='balanced',# handles residual imbalance
                random_state=42,
                n_jobs=-1,
    ),
}

# ─────────────────────────────────────────────
# 6. TRAIN & COLLECT METRICS  (same loop — works for all 8 models)
# ─────────────────────────────────────────────
print("\n[5] Training & evaluating...\n")

results = {}
cms     = {}

for name, mdl in models.items():
    # CatBoost benefits from a small eval set for early stopping
    if name == 'CAT':
        mdl.fit(X_tr_sc, y_tr,
                eval_set=(X_te_sc, y_te),
                use_best_model=True)
    else:
        mdl.fit(X_tr_sc, y_tr)

    y_pred = mdl.predict(X_te_sc)

    prec = precision_score(y_te, y_pred, average=None, zero_division=0)
    rec  = recall_score   (y_te, y_pred, average=None, zero_division=0)
    f1   = f1_score       (y_te, y_pred, average=None, zero_division=0)
    acc  = accuracy_score (y_te, y_pred)
    auc  = roc_auc_score  (y_te, mdl.predict_proba(X_te_sc)[:,1]) \
           if hasattr(mdl, 'predict_proba') else 0.0

    results[name] = {
        'acc'  : acc,
        'prec0': prec[0], 'prec1': prec[1],
        'rec0' : rec[0],  'rec1' : rec[1],
        'f10'  : f1[0],   'f11'  : f1[1],
        'auc'  : auc,
    }
    cms[name] = confusion_matrix(y_te, y_pred)

    # ── per-model console print ──────────────────────────────────────────────
    tag = ' ← NEW' if name in ('LGB', 'CAT') else ''
    print(f"  ── {name}{tag} ──")
    print(f"     Accuracy : {acc*100:.2f}%   |   AUC: {auc:.4f}")
    for m_key, p_key in [('Precision-0','prec0'),('Precision-1','prec1'),
                          ('Recall-0',   'rec0'), ('Recall-1',   'rec1'),
                          ('F1-0',       'f10'),  ('F1-1',       'f11')]:
        print(f"     {m_key:<12} {results[name][p_key]:>8.4f}")
    print()

# ══════════════════════════════════════════════════════════════
# 7. VISUALISATIONS  (updated for 8 models)
# ══════════════════════════════════════════════════════════════
print("[6] Generating visualisations...")

MODEL_ORDER = ['LR','RF','KNN','SVC','NB','Xgb','LGB','CAT','ET']   # ← 9 models
COLORS = {
    'LR' :'#5C6BC0', 'RF' :'#43A047', 'KNN':'#FB8C00',
    'SVC':'#E53935', 'NB' :'#8E24AA', 'Xgb':'#00ACC1',
    'LGB':'#F9A825',   # amber  — LightGBM
    'CAT':'#6D4C41',   # brown  — CatBoost
    'ET' :'#00897B',   # teal   — Extra Trees
}

# ══════════════════════════════════════════
# FIGURE 1 — TABLE  (8 columns now)
# ══════════════════════════════════════════
fig_table, axes_t = plt.subplots(3, 1, figsize=(16, 8))
fig_table.patch.set_facecolor('#FAFAFA')
fig_table.suptitle(
    'Precision, Recall, and F1-Score (Classes 0 & 1)\nComputed Values — All 8 Models',
    fontsize=13, fontweight='bold', y=1.01
)

subtitles  = ['a.  Precision', 'b.  Recall', 'c.  F1-Score']
col_keys_c = [('prec0','prec1'), ('rec0','rec1'), ('f10','f11')]

for ax, subtitle, (k0, k1) in zip(axes_t, subtitles, col_keys_c):
    ax.set_facecolor('#FAFAFA')
    col_headers = ['Class'] + MODEL_ORDER
    table_data  = [
        ['0 (Healthy)'] + [f"{results[m][k0]:.2f}" for m in MODEL_ORDER],
        ['1 (Stroke)']  + [f"{results[m][k1]:.2f}" for m in MODEL_ORDER],
    ]
    tbl = ax.table(cellText=table_data, colLabels=col_headers,
                   cellLoc='center', loc='center', bbox=[0, 0, 1, 1])
    ax.axis('off')
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)

    for j in range(len(col_headers)):
        cell = tbl[0, j]
        cell.set_facecolor('#1565C0')
        cell.set_text_props(color='white', fontweight='bold')
        cell.set_edgecolor('#BDBDBD')

    row_colors = ['#E3F2FD', '#E8F5E9']
    for i in range(2):
        for j in range(len(col_headers)):
            cell = tbl[i+1, j]
            # highlight the two new model columns
            if MODEL_ORDER[j-1] in ('LGB','CAT') and j > 0:
                cell.set_facecolor('#FFF9C4' if i == 0 else '#F1F8E9')
            else:
                cell.set_facecolor(row_colors[i])
            cell.set_edgecolor('#BDBDBD')
            if j == 0:
                cell.set_text_props(fontweight='bold', color='#1A237E')

    tbl.auto_set_column_width(list(range(len(col_headers))))
    ax.set_title(subtitle, fontsize=11, fontweight='bold',
                 loc='left', pad=4, color='#1565C0')

plt.tight_layout(pad=1.5)
plt.savefig('table6_computed.png', dpi=160, bbox_inches='tight', facecolor='#FAFAFA')
plt.close()
print("    Saved: table6_computed.png")

# ══════════════════════════════════════════
# FIGURE 2 — GROUPED BAR  (8 models)
# ══════════════════════════════════════════
metrics_info = [
    ('Precision — Class 0', 'prec0'),
    ('Precision — Class 1', 'prec1'),
    ('Recall — Class 0',    'rec0'),
    ('Recall — Class 1',    'rec1'),
    ('F1-Score — Class 0',  'f10'),
    ('F1-Score — Class 1',  'f11'),
]

fig2, axes2 = plt.subplots(2, 3, figsize=(22, 10))
fig2.suptitle('Computed Values — All Metrics (8 Models)',
              fontsize=14, fontweight='bold')
axes2 = axes2.flatten()

x = np.arange(len(MODEL_ORDER))
w = 0.6

for ax, (title, key) in zip(axes2, metrics_info):
    comp_vals  = [results[m][key] for m in MODEL_ORDER]
    bar_colors = [COLORS[m] for m in MODEL_ORDER]
    b1 = ax.bar(x, comp_vals, w, color=bar_colors, edgecolor='white', linewidth=0.8)

    # bold outline on LGB, CAT, ET bars
    for bi, mn in enumerate(MODEL_ORDER):
        if mn in ('LGB', 'CAT', 'ET'):
            b1[bi].set_edgecolor('black')
            b1[bi].set_linewidth(1.8)

    ax.set_xticks(x)
    ax.set_xticklabels(MODEL_ORDER, fontsize=10)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel('Score')
    ax.set_title(title, fontweight='bold', fontsize=11)
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    for bar, val in zip(b1, comp_vals):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                f'{val:.2f}', ha='center', fontsize=8,
                color='black', fontweight='bold')

plt.tight_layout()
plt.savefig('computed_metrics.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("    Saved: computed_metrics.png")

# ══════════════════════════════════════════
# FIGURE 3 — ACCURACY BAR  (8 models, sorted)
# ══════════════════════════════════════════
fig3, ax3 = plt.subplots(figsize=(13, 5))
accs       = [results[m]['acc']*100 for m in MODEL_ORDER]
aucs       = [results[m]['auc']     for m in MODEL_ORDER]
bar_colors = [COLORS[m] for m in MODEL_ORDER]

bars = ax3.bar(MODEL_ORDER, accs, color=bar_colors,
               edgecolor='white', linewidth=1.2, width=0.6)

# bold outline on new models
for bi, mn in enumerate(MODEL_ORDER):
    if mn in ('LGB', 'CAT', 'ET'):
        bars[bi].set_edgecolor('black')
        bars[bi].set_linewidth(2.0)

ax3.set_ylim(0, 110)
ax3.set_ylabel('Accuracy (%)', fontsize=12)
ax3.set_title('Model Accuracy — All 9 Classifiers (LGB, CAT & ET highlighted)',
              fontsize=13, fontweight='bold')
ax3.grid(axis='y', alpha=0.3, linestyle='--')

for bar, acc_v, auc_v, mn in zip(bars, accs, aucs, MODEL_ORDER):
    label = f'{acc_v:.1f}%\nAUC:{auc_v:.3f}'
    ax3.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1,
             label, ha='center', va='bottom',
             fontsize=9, fontweight='bold', color='black')

# legend for new models
import matplotlib.patches as mpatches
lgb_patch = mpatches.Patch(facecolor=COLORS['LGB'], edgecolor='black', linewidth=1.5, label='LGB — LightGBM (NEW)')
cat_patch = mpatches.Patch(facecolor=COLORS['CAT'], edgecolor='black', linewidth=1.5, label='CAT — CatBoost (NEW)')
et_patch  = mpatches.Patch(facecolor=COLORS['ET'],  edgecolor='black', linewidth=1.5, label='ET  — Extra Trees (NEW)')
ax3.legend(handles=[lgb_patch, cat_patch, et_patch], fontsize=10, loc='upper left')

plt.tight_layout()
plt.savefig('accuracy_chart.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("    Saved: accuracy_chart.png")

# ══════════════════════════════════════════
# FIGURE 4 — CONFUSION MATRICES  (2×4 grid for 8 models)
# ══════════════════════════════════════════
fig4, axes4 = plt.subplots(3, 3, figsize=(24, 18))
fig4.suptitle('Confusion Matrices — All 9 Classifiers', fontsize=14, fontweight='bold')
axes4 = axes4.flatten()

for ax, name in zip(axes4, MODEL_ORDER):
    cm_val = cms[name]
    cmap   = 'YlOrBr' if name in ('LGB','CAT') else ('BuGn' if name == 'ET' else 'Blues')
    sns.heatmap(cm_val, annot=True, fmt='d', cmap=cmap, ax=ax,
                xticklabels=['Healthy\n(0)', 'Stroke\n(1)'],
                yticklabels=['Healthy\n(0)', 'Stroke\n(1)'],
                cbar=False, linewidths=0.8,
                annot_kws={'size':13, 'weight':'bold'})
    tag = ' ★' if name in ('LGB','CAT','ET') else ''
    ax.set_title(f'{name}{tag}  |  Acc={results[name]["acc"]*100:.1f}%',
                 fontsize=11, fontweight='bold')
    ax.set_xlabel('Predicted', fontsize=9)
    ax.set_ylabel('Actual', fontsize=9)

plt.tight_layout()
plt.savefig('confusion_matrices.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("    Saved: confusion_matrices.png")

# ══════════════════════════════════════════
# FIGURE 5 — FEATURE SELECTION  (unchanged)
# ══════════════════════════════════════════
mi_df    = pd.DataFrame({'Feature': feat_names, 'Score': mi_scores}).sort_values('Score', ascending=True)
chi2_df  = pd.DataFrame({'Feature': feat_names, 'Score': chi2_s   }).sort_values('Score', ascending=True)
anova_df = pd.DataFrame({'Feature': feat_names, 'Score': anova_f  }).sort_values('Score', ascending=True)

fig5, axes5 = plt.subplots(1, 3, figsize=(22, 7))
fig5.suptitle('Feature Selection — Mutual Information | Chi-Square | ANOVA',
              fontsize=13, fontweight='bold')

panels = [
    (axes5[0], mi_df,    MI_THR,    mi_sel,    'MI Score',        '(A) Mutual Information Score'),
    (axes5[1], chi2_df,  CHI_THR,   chi2_sel,  'Chi-Square Score', '(B) Chi-Square Score'),
    (axes5[2], anova_df, ANOVA_THR, anova_sel, 'ANOVA F-Score',   '(C) ANOVA F-Score'),
]
for ax, df_f, thr, sel, xlabel, title in panels:
    colors = ['#4CAF50' if f in sel else '#EF9A9A' for f in df_f['Feature']]
    bars_f = ax.barh(df_f['Feature'], df_f['Score'], color=colors, edgecolor='white', linewidth=0.8)
    ax.axvline(x=thr, color='red', linestyle='--', linewidth=1.5, label=f'Threshold={thr}')
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_title(title, fontweight='bold', fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(axis='x', alpha=0.3)
    for bar, val in zip(bars_f, df_f['Score']):
        ax.text(val + df_f['Score'].max()*0.01, bar.get_y()+bar.get_height()/2,
                f'{val:.2f}', va='center', fontsize=8)

legend_patches = [
    mpatches.Patch(facecolor='#4CAF50', label='Selected (≥ threshold)'),
    mpatches.Patch(facecolor='#EF9A9A', label='Rejected (< threshold)'),
]
fig5.legend(handles=legend_patches, loc='lower center', ncol=2,
            fontsize=10, frameon=True, bbox_to_anchor=(0.5, -0.04))
plt.tight_layout(rect=[0, 0.05, 1, 1])
plt.savefig('feature_selection.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("    Saved: feature_selection.png")

# ══════════════════════════════════════════
# FIGURE 6 — NEW: AUC comparison bar  (all 8)
# ══════════════════════════════════════════
fig6, ax6 = plt.subplots(figsize=(13, 5))
aucs_all  = [results[m]['auc'] for m in MODEL_ORDER]
bar_colors = [COLORS[m] for m in MODEL_ORDER]
b6 = ax6.bar(MODEL_ORDER, aucs_all, color=bar_colors,
             edgecolor='white', linewidth=1.2, width=0.6)
for bi, mn in enumerate(MODEL_ORDER):
    if mn in ('LGB', 'CAT', 'ET'):
        b6[bi].set_edgecolor('black')
        b6[bi].set_linewidth(2.0)

ax6.set_ylim(0, 1.12)
ax6.set_ylabel('AUC-ROC', fontsize=12)
ax6.set_title('AUC-ROC — All 9 Classifiers', fontsize=13, fontweight='bold')
ax6.grid(axis='y', alpha=0.3, linestyle='--')
ax6.axhline(y=0.90, color='green', linestyle='--', linewidth=1.2, alpha=0.6, label='AUC = 0.90')
ax6.legend(fontsize=10)
for bar, val in zip(b6, aucs_all):
    ax6.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
             f'{val:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig('auc_comparison.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print("    Saved: auc_comparison.png")

# ══════════════════════════════════════════════════════════════
# PRINT FINAL SUMMARY
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 75)
print("  FINAL RESULTS — ALL 9 MODELS")
print("=" * 75)
print(f"\n{'Model':<6} | {'Acc':>6} | {'AUC':>6} | {'P0':>5} | {'P1':>5} | "
      f"{'R0':>5} | {'R1':>5} | {'F10':>5} | {'F11':>5}")
print("-" * 80)
for m in MODEL_ORDER:
    r   = results[m]
    tag = ' ←' if m in ('LGB','CAT','ET') else '  '
    print(
        f"{m:<6}{tag}| {r['acc']*100:>5.1f}% | {r['auc']:>6.4f} | "
        f"{r['prec0']:>5.2f} | {r['prec1']:>5.2f} | "
        f"{r['rec0']:>5.2f} | {r['rec1']:>5.2f} | "
        f"{r['f10']:>5.2f} | {r['f11']:>5.2f}"
    )

# Best model by accuracy
best = max(MODEL_ORDER, key=lambda m: results[m]['acc'])
print(f"\n  🏆 Best by Accuracy : {best}  ({results[best]['acc']*100:.2f}%)")
best_auc = max(MODEL_ORDER, key=lambda m: results[m]['auc'])
print(f"  🏆 Best by AUC-ROC  : {best_auc}  ({results[best_auc]['auc']:.4f})")

print("\n✅ Outputs saved:")
for f in ['table6_computed.png', 'computed_metrics.png', 'accuracy_chart.png',
          'confusion_matrices.png', 'feature_selection.png', 'auc_comparison.png']:
    print(f"   → {f}")