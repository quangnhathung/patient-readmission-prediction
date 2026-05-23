"""
================================================================================
          PIPELINE XGBOOST + LGBM ENSEMBLE - PHIÊN BẢN TỐI ƯU TOÀN DIỆN
================================================================================
"""

import pandas as pd
import numpy as np
import xgboost as xgb
import lightgbm as lgb
import optuna
import os
import json
import warnings
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import ( roc_auc_score, confusion_matrix, roc_curve,
    precision_recall_curve,
    brier_score_loss
)

from core.feature import feature_engineering

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)



def find_optimal_threshold_fbeta(y_true, y_proba, beta=2.0):
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)
    f_beta_scores = np.where(
        (beta**2 * precisions[:-1] + recalls[:-1]) > 0,
        (1 + beta**2) * precisions[:-1] * recalls[:-1] / (beta**2 * precisions[:-1] + recalls[:-1]), 0
    )
    fpr, tpr, roc_thresholds = roc_curve(y_true, y_proba)
    youden_threshold = roc_thresholds[np.argmax(tpr - fpr)]
    fbeta_threshold = thresholds[np.argmax(f_beta_scores)]
    return fbeta_threshold, youden_threshold

def plot_evaluation_charts(y_test, xgb_proba, lgb_proba, ensemble_proba, threshold, viz_dir):
    plt.style.use('ggplot')
    fig = plt.figure(figsize=(18, 5))
    
    ax1 = plt.subplot(1, 3, 1)
    for name, proba, color in [('XGBoost (Calibrated)', xgb_proba, 'blue'), 
                               ('LightGBM (Calibrated)', lgb_proba, 'green'), 
                               ('Ensemble Blend', ensemble_proba, 'red')]:
        fpr, tpr, _ = roc_curve(y_test, proba)
        auc = roc_auc_score(y_test, proba)
        ax1.plot(fpr, tpr, label=f'{name} (AUC={auc:.4f})', color=color, lw=2)
    ax1.plot([0, 1], [0, 1], 'k--', lw=1)
    ax1.set_title('ROC Curve Comparison', fontweight='bold')
    ax1.set_xlabel('False Positive Rate')
    ax1.set_ylabel('True Positive Rate')
    ax1.legend(loc='lower right')

    ax2 = plt.subplot(1, 3, 2)
    y_pred = (ensemble_proba >= threshold).astype(int)
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax2, 
                xticklabels=['Không (0)', 'Có (1)'], yticklabels=['Không (0)', 'Có (1)'])
    ax2.set_title(f'Ensemble Confusion Matrix\n(Threshold = {threshold:.4f})', fontweight='bold')
    ax2.set_ylabel('Thực tế')
    ax2.set_xlabel('Dự đoán')

    ax3 = plt.subplot(1, 3, 3)
    fraction_of_positives, mean_predicted_value = calibration_curve(y_test, ensemble_proba, n_bins=10)
    ax3.plot(mean_predicted_value, fraction_of_positives, "s-", color='red', label='Ensemble Calibrated')
    ax3.plot([0, 1], [0, 1], "k:", label="Perfectly Calibrated")
    ax3.set_title('Calibration Curve (Reliability Diagram)', fontweight='bold')
    ax3.set_xlabel('Xác suất dự đoán trung bình')
    ax3.set_ylabel('Tỷ lệ thực tế (Fraction of Positives)')
    ax3.legend(loc='lower right')

    plt.tight_layout()
    plt.savefig(os.path.join(viz_dir, 'model_evaluation_report.png'), dpi=200, bbox_inches='tight')
    plt.close()


def xgb_objective(trial, X_tr, y_tr, skf, scale_weight, use_gpu=True):
    device = 'cuda' if use_gpu else 'cpu'
    param = {
        'objective': 'binary:logistic', 'tree_method': 'hist', 'device': device,
        'enable_categorical': True, 'scale_pos_weight': scale_weight, 'eval_metric': 'auc',
        'n_estimators': trial.suggest_int('n_estimators', 300, 1000),
        'learning_rate': trial.suggest_float('lr', 0.005, 0.08, log=True),
        'max_depth': trial.suggest_int('max_depth', 3, 7),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 20),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.4, 1.0),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-4, 10.0, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-4, 10.0, log=True),
        'gamma': trial.suggest_float('gamma', 0, 3)
    }
    
    aucs = []
    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_tr, y_tr)):
        X_fold_tr, X_fold_val = X_tr.iloc[train_idx], X_tr.iloc[val_idx]
        y_fold_tr, y_fold_val = y_tr.iloc[train_idx], y_tr.iloc[val_idx]
        
        model = xgb.XGBClassifier(**param, early_stopping_rounds=40, verbosity=0)
        model.fit(X_fold_tr, y_fold_tr, eval_set=[(X_fold_val, y_fold_val)], verbose=False)
        model.set_params(device='cpu')
        aucs.append(roc_auc_score(y_fold_val, model.predict_proba(X_fold_val)[:, 1]))
        
        trial.report(np.mean(aucs), fold_idx)
        if trial.should_prune(): raise optuna.exceptions.TrialPruned()
    return np.mean(aucs)

def lgb_objective(trial, X_tr, y_tr, skf, scale_weight, cat_features, use_gpu=True):
    device_type = 'gpu' if use_gpu else 'cpu'
    param = {
        'objective': 'binary', 'metric': 'auc', 'verbosity': -1, 'boosting_type': 'gbdt',
        'device_type': device_type,
        'scale_pos_weight': scale_weight,
        'n_estimators': trial.suggest_int('n_estimators', 300, 1000),
        'learning_rate': trial.suggest_float('lr', 0.005, 0.08, log=True),
        'num_leaves': trial.suggest_int('num_leaves', 20, 127),
        'min_child_samples': trial.suggest_int('min_child_samples', 10, 100),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0), 'subsample_freq': 1,
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.4, 1.0),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-4, 10.0, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-4, 10.0, log=True),
    }
    
    aucs = []
    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_tr, y_tr)):
        X_fold_tr, X_fold_val = X_tr.iloc[train_idx], X_tr.iloc[val_idx]
        y_fold_tr, y_fold_val = y_tr.iloc[train_idx], y_tr.iloc[val_idx]
        
        model = lgb.LGBMClassifier(**param)
        model.fit(X_fold_tr, y_fold_tr, eval_set=[(X_fold_val, y_fold_val)], 
                  categorical_feature=cat_features,
                  callbacks=[lgb.early_stopping(40, verbose=False)])
        aucs.append(roc_auc_score(y_fold_val, model.predict_proba(X_fold_val)[:, 1]))
        
        trial.report(np.mean(aucs), fold_idx)
        if trial.should_prune(): raise optuna.exceptions.TrialPruned()
    return np.mean(aucs)


def run_training_pipeline(cfg: dict):
    os.makedirs(cfg['models_dir'], exist_ok=True)
    os.makedirs(cfg['viz_dir'],    exist_ok=True)
    
    print("=" * 70)
    print("🚀 PIPELINE V3 — XGBOOST + LGBM ENSEMBLE (CÓ CALIBRATION & ĐỒ THỊ)")
    print("=" * 70)

    print("\n[1/8] Tải dữ liệu & Feature Engineering...")
    df = pd.read_csv(cfg['data_path'])
    df.replace('?', np.nan, inplace=True)
    
    df.drop(columns=[c for c in ['encounter_id', 'patient_nbr', 'weight', 'payer_code', 'medical_specialty'] if c in df.columns], inplace=True)
    
    unique_vals = df['readmitted'].astype(str).unique()
    if any(val in ['<30', '>30', 'NO'] for val in unique_vals):
        df['readmitted'] = (df['readmitted'] == '<30').astype(int)
        
    if 'discharge_disposition_id' in df.columns:
        df = df[~df['discharge_disposition_id'].isin([11, 13, 14, 19, 20, 21])]

    df = feature_engineering(df)
    
    X = df.drop(columns=['readmitted'])
    y = df['readmitted']
    
    for col in X.select_dtypes(include=['object']).columns:
        X[col] = X[col].astype('category')
        
    cat_features = X.select_dtypes(include=['category']).columns.tolist()

    print("\n[2/8] Chia tập dữ liệu (Train 65% / Valid 15% / Test 20%)...")
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=cfg['test_size'], random_state=cfg['random_state'], stratify=y)
    valid_ratio = cfg['valid_size'] / (1 - cfg['test_size'])
    X_train, X_valid, y_train, y_valid = train_test_split(X_temp, y_temp, test_size=valid_ratio, random_state=cfg['random_state'], stratify=y_temp)
    
    X_trainval, y_trainval = pd.concat([X_train, X_valid]), pd.concat([y_train, y_valid])
    
    scale_weight = (y_trainval == 0).sum() / (y_trainval == 1).sum()
    skf = StratifiedKFold(n_splits=cfg['n_splits_cv'], shuffle=True, random_state=cfg['random_state'])
    
    print(f"\n[3/8] Optuna tuning XGBoost ({cfg['n_trials_xgb']} trials)...")
    study_xgb = optuna.create_study(direction='maximize', pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=2))
    study_xgb.optimize(lambda t: xgb_objective(t, X_trainval, y_trainval, skf, scale_weight, cfg['use_gpu']), n_trials=cfg['n_trials_xgb'])
    
    print(f"\n[4/8] Optuna tuning LightGBM ({cfg['n_trials_lgb']} trials - Chạy bằng GPU)...")
    study_lgb = optuna.create_study(direction='maximize', pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=2))
    # [YÊU CẦU]: Truyền cấu hình use_gpu vào hàm LightGBM
    study_lgb.optimize(lambda t: lgb_objective(t, X_trainval, y_trainval, skf, scale_weight, cat_features, cfg['use_gpu']), n_trials=cfg['n_trials_lgb'])
    
    print("\n[5&6/8] Huấn luyện và Hiệu chuẩn xác suất (Cross-Validation 3-Fold)...")
    xgb_best = study_xgb.best_params.copy()
    xgb_best.update({'objective': 'binary:logistic', 'tree_method': 'hist', 'device': 'cuda' if cfg['use_gpu'] else 'cpu', 'enable_categorical': True, 'scale_pos_weight': scale_weight, 'eval_metric': 'auc'})
    
    lgb_best = study_lgb.best_params.copy()
    # [YÊU CẦU]: GPU cho LightGBM Base Model
    lgb_best.update({'objective': 'binary', 'metric': 'auc', 'verbosity': -1, 'scale_pos_weight': scale_weight, 'device_type': 'gpu' if cfg['use_gpu'] else 'cpu'})

    base_xgb = xgb.XGBClassifier(**xgb_best, verbosity=0)
    base_lgb = lgb.LGBMClassifier(**lgb_best)

    calibrated_xgb = CalibratedClassifierCV(estimator=base_xgb, method='isotonic', cv=3)
    calibrated_xgb.fit(X_trainval, y_trainval)
    
    calibrated_lgb = CalibratedClassifierCV(estimator=base_lgb, method='isotonic', cv=3)
    calibrated_lgb.fit(X_trainval, y_trainval, categorical_feature=cat_features)

    print("\n[7/8] Ensemble & Tìm threshold tối ưu...")
    xgb_proba_val, lgb_proba_val = calibrated_xgb.predict_proba(X_valid)[:, 1], calibrated_lgb.predict_proba(X_valid)[:, 1]
    xgb_proba_test, lgb_proba_test = calibrated_xgb.predict_proba(X_test)[:, 1], calibrated_lgb.predict_proba(X_test)[:, 1]
    
    best_w, best_val_auc = 0.5, 0.0
    for w in np.arange(0.1, 1.0, 0.05):
        blend = w * xgb_proba_val + (1 - w) * lgb_proba_val
        if roc_auc_score(y_valid, blend) > best_val_auc:
            best_val_auc, best_w = roc_auc_score(y_valid, blend), w
            
    ensemble_proba = best_w * xgb_proba_test + (1 - best_w) * lgb_proba_test
    optimal_threshold, youden_threshold = find_optimal_threshold_fbeta(y_test, ensemble_proba, beta=cfg['beta'])
    
    print("\n[8/8] Đánh giá, Vẽ Đồ thị & Lưu Mô hình Pipeline...")
    
    plot_evaluation_charts(y_test, xgb_proba_test, lgb_proba_test, ensemble_proba, optimal_threshold, cfg['viz_dir'])
    
    joblib.dump(calibrated_xgb, os.path.join(cfg['models_dir'], 'calibrated_xgb_v3.joblib'))
    joblib.dump(calibrated_lgb, os.path.join(cfg['models_dir'], 'calibrated_lgb_v3.joblib'))
    
    # [FIX LỖI CRASH]: Fit lại base_xgb 1 lần trên toàn bộ data để có thể lưu file JSON thuần túy
    base_xgb.fit(X_trainval, y_trainval, verbose=False)
    base_xgb.save_model(os.path.join(cfg['models_dir'], 'base_xgb_fallback.json'))
    
    schema = {col: str(dtype) for col, dtype in X_train.dtypes.items()}
    meta = {
        'xgb_weight': best_w, 'lgb_weight': 1 - best_w,
        'optimal_threshold_f2': optimal_threshold,
        'test_ensemble_auc': roc_auc_score(y_test, ensemble_proba),
        'brier_score_loss': brier_score_loss(y_test, ensemble_proba)
    }
    with open(os.path.join(cfg['models_dir'], 'model_schema_v3.json'), 'w') as f: json.dump(schema, f, indent=4)
    with open(os.path.join(cfg['models_dir'], 'ensemble_meta_v3.json'), 'w') as f: json.dump(meta, f, indent=4)
    
    print(f"\n✅ Đã xuất 3 biểu đồ đánh giá tại: {cfg['viz_dir']}/model_evaluation_report.png")
    print(f"✅ Độ tin cậy xác suất (Brier Score): {brier_score_loss(y_test, ensemble_proba):.4f}")
    print(f"✅ Optimal Threshold: {optimal_threshold:.4f} | Final Ensemble AUC: {meta['test_ensemble_auc']:.4f}")
