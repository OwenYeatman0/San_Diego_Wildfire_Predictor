import xgboost as xgb
import pandas as pd
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.metrics import classification_report, roc_auc_score, average_precision_score


def compute_positive_weight(y):
    positive = y.sum()
    negative = len(y) - positive
    if positive == 0:
        raise ValueError('No positive examples in training data.')
    return negative / positive


def train_and_evaluate(training_df, feature_cols, target_col='burned', group_col='fire_id', n_splits=5):
    X = training_df[feature_cols]
    y = training_df[target_col]
    groups = training_df[group_col]

    if groups.nunique() < n_splits:
        raise ValueError(f'Only {groups.nunique()} fires; need at least n_splits={n_splits}.')

    gkf = GroupKFold(n_splits=n_splits)
    fold_scores = []
    baseline_scores = []
    pr_scores = []
    oof_probs = np.full(len(training_df), np.nan)

    for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups)):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        if y_test.nunique() < 2:
            print(f'Fold {fold+1}: test fold has one class, skipping.')
            continue

        pw = compute_positive_weight(y_train)
        print(f'scale positive weight: {pw:.2f}')

        model = xgb.XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            scale_pos_weight=pw, eval_metric='auc', random_state=1
        )
        model.fit(X_train, y_train)

        probabilities = model.predict_proba(X_test)[:, 1]
        predictions = model.predict(X_test)
        oof_probs[test_idx] = probabilities

        auc = roc_auc_score(y_test, probabilities)
        fold_scores.append(auc)
        pr_scores.append(average_precision_score(y_test, probabilities))
        baseline_scores.append(roc_auc_score(y_test, -X_test['dist_to_current_perim']))

        print(f'\n Fold {fold+1} - Auc: {auc:.3f} ---')
        print(classification_report(y_test, predictions, zero_division=0))

    print(f'\n Mean AUC across folds: {np.mean(fold_scores):.3f} '
          f'(range: {min(fold_scores):.3f} - {max(fold_scores):.3f})')
    print(f' Mean PR AUC across folds: {np.mean(pr_scores):.3f}')
    print(f' Distance-only baseline AUC: {np.mean(baseline_scores):.3f}')

    return fold_scores, oof_probs


def train_final(training_df, feature_cols, target_col='burned'):
    X = training_df[feature_cols]
    y = training_df[target_col]
    pw = compute_positive_weight(y)

    model = xgb.XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        scale_pos_weight=pw, eval_metric='auc', random_state=1
    )
    model.fit(X, y)
    return model


def get_feature_col_importance(model, feature_cols):
    return pd.DataFrame({
        'feature': feature_cols,
        'importance': model.feature_importances_}).sort_values('importance', ascending=False)


def save_model(model, path='wildfire_model.json'):
    model.save_model(path)


def load_model(path='wildfire_model.json'):
    model = xgb.XGBClassifier()
    model.load_model(path)
    return model