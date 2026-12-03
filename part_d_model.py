"""Part D — Tasks 1 to 6: Baseline split, leakage audit, 16-model CV benchmark,
imbalance comparison, INR threshold optimization, coefficients, and out-of-fold scoring."""
import json
import os
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42

NUMERIC_CANDIDATES = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb",
]
CAT_CANDIDATES = ["line", "contract"]
CANDIDATES = NUMERIC_CANDIDATES + CAT_CANDIDATES


def load_data():
    """Load Part B's subscriber_features.csv in exact file order and fill empty ticket counts with 0."""
    df = pd.read_csv("outputs/subscriber_features.csv")
    df["tickets_90d"] = df["tickets_90d"].fillna(0)
    df["high_priority_tickets"] = df["high_priority_tickets"].fillna(0)

    X = pd.get_dummies(df[CANDIDATES], columns=CAT_CANDIDATES, drop_first=True).astype(float)
    y = df["churned"].astype(int)
    return df, X, y


def make_lr():
    return LogisticRegression(max_iter=1000, random_state=SEED)


def build_pipeline(model):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


def run_leakage_audit(df, X, y, train_idx, test_idx):
    """Task 2: Single-feature ROC-AUC scan (11 features) and clean vs with_leaks LR comparison."""
    scan_rows = []
    for col in NUMERIC_CANDIDATES:
        vals = df[col].copy()
        if col == "avg_resolution_hours":
            vals = vals.fillna(vals.median())
        auc = float(roc_auc_score(y, vals))
        auc_dfree = max(auc, 1.0 - auc)
        scan_rows.append({
            "feature": col,
            "single_feature_auc": round(auc_dfree, 4),
            "flagged": bool(auc_dfree >= 0.90),
        })

    # Two leak candidates: retention_offer_declined and cancellation_reason (is not empty -> 0/1)
    ret_vals = df["retention_offer_declined"].astype(float)
    ret_auc = float(roc_auc_score(y, ret_vals))
    ret_auc_dfree = max(ret_auc, 1.0 - ret_auc)
    scan_rows.append({
        "feature": "retention_offer_declined",
        "single_feature_auc": round(ret_auc_dfree, 4),
        "flagged": bool(ret_auc_dfree >= 0.90),
    })

    cancel_ind = df["cancellation_reason"].fillna("").astype(str).str.strip().ne("").astype(int)
    can_auc = float(roc_auc_score(y, cancel_ind))
    can_auc_dfree = max(can_auc, 1.0 - can_auc)
    scan_rows.append({
        "feature": "cancellation_reason",
        "single_feature_auc": round(can_auc_dfree, 4),
        "flagged": bool(can_auc_dfree >= 0.90),
    })

    scan_df = pd.DataFrame(scan_rows, columns=["feature", "single_feature_auc", "flagged"])
    scan_df = scan_df.sort_values("single_feature_auc", ascending=False).reset_index(drop=True)
    scan_df.to_csv("outputs/leakage_scan.csv", index=False)

    # Compare clean vs with_leaks logistic regression on the exact same train/test split
    X_leaks = X.copy()
    X_leaks["retention_offer_declined"] = ret_vals.values
    X_leaks["cancellation_reason"] = cancel_ind.values.astype(float)

    comp_rows = []
    for variant, feat_df in [("clean", X), ("with_leaks", X_leaks)]:
        pipe = build_pipeline(make_lr())
        pipe.fit(feat_df.iloc[train_idx], y.iloc[train_idx])
        probs = pipe.predict_proba(feat_df.iloc[test_idx])[:, 1]
        test_auc = float(roc_auc_score(y.iloc[test_idx], probs))

        coefs = np.abs(pipe.named_steps["logisticregression"].coef_[0])
        max_idx = int(np.argmax(coefs))
        largest = float(coefs[max_idx])
        median_other = float(np.median(np.delete(coefs, max_idx)))
        comp_rows.append({
            "variant": variant,
            "test_auc": round(test_auc, 4),
            "largest_abs_coefficient": round(largest, 4),
            "median_abs_other_coefficients": round(median_other, 4),
        })

    comp_df = pd.DataFrame(
        comp_rows,
        columns=["variant", "test_auc", "largest_abs_coefficient", "median_abs_other_coefficients"],
    )
    comp_df.to_csv("outputs/leakage_model_comparison.csv", index=False)
    return scan_df, comp_df


def run_model_comparison(X_train, y_train, cv):
    """Task 3: 5-fold stratified CV across all 16 models inside the leakage-safe pipeline."""
    models = [
        ("lr", make_lr()),
        ("knn_k3", KNeighborsClassifier(n_neighbors=3)),
        ("knn_k5", KNeighborsClassifier(n_neighbors=5)),
        ("knn_k7", KNeighborsClassifier(n_neighbors=7)),
        ("knn_k9", KNeighborsClassifier(n_neighbors=9)),
        ("knn_k11", KNeighborsClassifier(n_neighbors=11)),
        ("knn_k7_manhattan", KNeighborsClassifier(n_neighbors=7, p=1)),
        ("dt_entropy", DecisionTreeClassifier(criterion="entropy", random_state=SEED)),
        ("dt_gini", DecisionTreeClassifier(criterion="gini", random_state=SEED)),
        ("dt_entropy_d4", DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=SEED)),
        ("rf_10", RandomForestClassifier(n_estimators=10, random_state=SEED)),
        ("rf_20", RandomForestClassifier(n_estimators=20, random_state=SEED)),
        ("rf_50", RandomForestClassifier(n_estimators=50, random_state=SEED)),
        ("rf_100", RandomForestClassifier(n_estimators=100, random_state=SEED)),
        ("gb_lr0.1", GradientBoostingClassifier(learning_rate=0.1, max_depth=3, n_estimators=100, random_state=SEED)),
        ("gb_lr0.5", GradientBoostingClassifier(learning_rate=0.5, max_depth=3, n_estimators=100, random_state=SEED)),
    ]

    rows = []
    for name, est in models:
        pipe = build_pipeline(est)
        res = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=["f1", "roc_auc", "accuracy"],
            return_train_score=True,
        )
        f1_mean = float(np.mean(res["test_f1"]))
        f1_std = float(np.std(res["test_f1"], ddof=1))
        auc_mean = float(np.mean(res["test_roc_auc"]))
        auc_std = float(np.std(res["test_roc_auc"], ddof=1))
        acc_mean = float(np.mean(res["test_accuracy"]))
        tr_acc_mean = float(np.mean(res["train_accuracy"]))
        fit_sec = float(np.mean(res["fit_time"]))

        rows.append({
            "model": name,
            "cv_f1_mean": round(f1_mean, 4),
            "cv_f1_std": round(f1_std, 4),
            "cv_auc_mean": round(auc_mean, 4),
            "cv_auc_std": round(auc_std, 4),
            "cv_auc_low": round(auc_mean - 2.0 * auc_std, 4),
            "cv_auc_high": round(auc_mean + 2.0 * auc_std, 4),
            "cv_accuracy_mean": round(acc_mean, 4),
            "train_accuracy_mean": round(tr_acc_mean, 4),
            "fit_seconds_mean": round(fit_sec, 6),
        })

    mc_df = pd.DataFrame(
        rows,
        columns=[
            "model", "cv_f1_mean", "cv_f1_std", "cv_auc_mean", "cv_auc_std",
            "cv_auc_low", "cv_auc_high", "cv_accuracy_mean", "train_accuracy_mean", "fit_seconds_mean",
        ],
    )
    mc_df.to_csv("outputs/model_comparison.csv", index=False)
    return mc_df


def run_imbalance_comparison(X_train, X_test, y_train, y_test):
    """Task 4: Compare none, class_weight_balanced, and SMOTE on test split at 0.5 cut-off."""
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_tr_scaled = scaler.fit_transform(imputer.fit_transform(X_train))
    X_te_scaled = scaler.transform(imputer.transform(X_test))

    X_smote, y_smote = SMOTE(random_state=SEED).fit_resample(X_tr_scaled, y_train)

    variants = [
        ("none", make_lr(), X_tr_scaled, y_train),
        ("class_weight_balanced", LogisticRegression(max_iter=1000, random_state=SEED, class_weight="balanced"), X_tr_scaled, y_train),
        ("smote", make_lr(), X_smote, y_smote),
    ]

    rows = []
    plain_lr = None
    plain_test_probs = None

    for strategy, clf, X_fit, y_fit in variants:
        clf.fit(X_fit, y_fit)
        preds = clf.predict(X_te_scaled)
        probs = clf.predict_proba(X_te_scaled)[:, 1]
        if strategy == "none":
            plain_lr = clf
            plain_test_probs = probs
        rows.append({
            "strategy": strategy,
            "accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        })

    imb_df = pd.DataFrame(rows, columns=["strategy", "accuracy", "precision", "recall", "f1", "roc_auc"])
    imb_df.to_csv("outputs/imbalance_comparison.csv", index=False)
    return imb_df, plain_lr, plain_test_probs, int(len(y_smote)), int(np.sum(y_smote))


def run_threshold_optimization(y_test, test_probs):
    """Task 5: Evaluate thresholds 0.10..0.70 by INR net value and pick the optimal threshold."""
    thresholds = [round(0.10 + 0.05 * i, 2) for i in range(13)]
    y_true = y_test.to_numpy(dtype=int)

    rows = []
    for t in thresholds:
        preds = (test_probs >= t).astype(int)
        tp = int(np.sum((preds == 1) & (y_true == 1)))
        fp = int(np.sum((preds == 1) & (y_true == 0)))
        fn = int(np.sum((preds == 0) & (y_true == 1)))
        prec = float(precision_score(y_true, preds, zero_division=0))
        rec = float(recall_score(y_true, preds, zero_division=0))
        f1 = float(f1_score(y_true, preds, zero_division=0))
        net_val = round(tp * 0.35 * 4800.0 - (tp + fp) * 500.0, 2)
        rows.append({
            "threshold": t,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "net_value_inr": net_val,
        })

    th_df = pd.DataFrame(
        rows,
        columns=["threshold", "tp", "fp", "fn", "precision", "recall", "f1", "net_value_inr"],
    )
    th_df.to_csv("outputs/threshold_table.csv", index=False)

    # Net-value optimum
    best_nv_idx = int(th_df["net_value_inr"].idxmax())
    chosen_t = float(th_df.loc[best_nv_idx, "threshold"])
    best_nv = float(th_df.loc[best_nv_idx, "net_value_inr"])

    # F1 optimum (on tie, take lower threshold — idxmax returns the first/lowest index)
    best_f1_idx = int(th_df["f1"].idxmax())
    f1_opt_t = float(th_df.loc[best_f1_idx, "threshold"])
    nv_at_f1 = float(th_df.loc[best_f1_idx, "net_value_inr"])

    chosen = {
        "threshold": chosen_t,
        "net_value_inr": best_nv,
        "f1_optimal_threshold": f1_opt_t,
        "net_value_at_f1_optimal_inr": nv_at_f1,
    }
    with open("outputs/chosen_threshold.json", "w", encoding="utf-8") as f:
        json.dump(chosen, f, indent=2)

    return th_df, chosen


def run_coefficients_and_oof_scores(df, X, y, plain_lr, chosen_t, cv):
    """Task 6: Export standardised LR coefficients and 5-fold out-of-fold churn scores for all 2,388 rows."""
    coef_df = pd.DataFrame({
        "feature": list(X.columns),
        "coefficient": np.round(plain_lr.coef_[0], 4),
    })
    coef_df.to_csv("outputs/lr_coefficients.csv", index=False)

    pipe = build_pipeline(make_lr())
    oof_probs = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
    oof_probs_rounded = np.round(oof_probs, 4)

    def assign_band(p):
        if p >= chosen_t:
            return "High"
        if p >= chosen_t / 2.0:
            return "Medium"
        return "Low"

    bands = [assign_band(p) for p in oof_probs_rounded]
    scores_df = pd.DataFrame({
        "subscriber_id": df["subscriber_id"].values,
        "churn_probability": oof_probs_rounded,
        "risk_band": bands,
    })
    scores_df.to_csv("outputs/churn_scores.csv", index=False)

    eval_df = scores_df.copy()
    eval_df["churned"] = y.values
    rows_per_band = {}
    churn_rate_per_band = {}
    for band in ["High", "Medium", "Low"]:
        sub = eval_df.loc[eval_df["risk_band"] == band]
        rows_per_band[band] = int(len(sub))
        churn_rate_per_band[band] = round(float(sub["churned"].mean()), 4) if len(sub) > 0 else 0.0

    summary = {
        "oof_roc_auc": round(float(roc_auc_score(y, oof_probs)), 4),
        "threshold": chosen_t,
        "rows_per_band": rows_per_band,
        "churn_rate_per_band": churn_rate_per_band,
    }
    with open("outputs/churn_scores_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return coef_df, summary


def main():
    os.makedirs("outputs", exist_ok=True)
    df, X, y = load_data()

    # Fixed train/test split (preserve exact index positions for leakage comparison)
    indices = np.arange(len(df))
    train_idx, test_idx = train_test_split(indices, test_size=0.2, random_state=SEED, stratify=y)
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # Task 2: Leakage audit
    _, leak_comp = run_leakage_audit(df, X, y, train_idx, test_idx)

    # Task 3: 16-model CV benchmark
    mc_df = run_model_comparison(X_train, y_train, cv)

    # Task 4: Imbalance strategies
    imb_df, plain_lr, test_probs, smote_rows, smote_churners = run_imbalance_comparison(
        X_train, X_test, y_train, y_test
    )

    # Task 1 (+ Task 4 SMOTE counts): split_and_baseline.json
    lazy_preds = np.zeros(len(y_test), dtype=int)
    split_baseline = {
        "train_rows": int(len(y_train)),
        "test_rows": int(len(y_test)),
        "train_churners": int(y_train.sum()),
        "test_churners": int(y_test.sum()),
        "lazy_accuracy": round(float(accuracy_score(y_test, lazy_preds)), 4),
        "lazy_recall": int(recall_score(y_test, lazy_preds, zero_division=0)),
        "smote_train_rows": smote_rows,
        "smote_train_churners": smote_churners,
    }
    with open("outputs/split_and_baseline.json", "w", encoding="utf-8") as f:
        json.dump(split_baseline, f, indent=2)

    # Task 5: Threshold optimization by INR net value
    _, chosen = run_threshold_optimization(y_test, test_probs)

    # Task 6: LR coefficients and out-of-fold scores
    _, oof_summary = run_coefficients_and_oof_scores(df, X, y, plain_lr, chosen["threshold"], cv)

    print("Part D complete.")
    print("Split & baseline:", split_baseline)
    print("\nLeakage comparison:\n", leak_comp.to_string(index=False))
    print("\nTop 5 CV models by AUC:\n", mc_df.sort_values("cv_auc_mean", ascending=False).head(5)[["model", "cv_f1_mean", "cv_auc_mean", "train_accuracy_mean"]].to_string(index=False))
    print("\nImbalance comparison:\n", imb_df.to_string(index=False))
    print("\nChosen threshold:", chosen)
    print("\nOOF summary:", oof_summary)


if __name__ == "__main__":
    main()