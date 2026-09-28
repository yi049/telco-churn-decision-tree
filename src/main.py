import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_curve, auc
from sklearn.inspection import permutation_importance
from pipeline import load_and_preprocess, split_and_resample

def get_data_path():
    """自動偵測資料集路徑，無論是在專案根目錄或 src 目錄下執行皆可相容"""
    possible_paths = [
        os.path.join("data", "telecom_customer_churn.csv"),
        os.path.join("..", "data", "telecom_customer_churn.csv"),
        "telecom_customer_churn.csv"
    ]
    for path in possible_paths:
        if os.path.exists(path):
            return path
    raise FileNotFoundError("找不到 telecom_customer_churn.csv，請確認檔案放置於 data/ 目錄下。")

def main():
    data_path = get_data_path()
    print(f"▶ 載入資料路徑：{data_path}")
    df = load_and_preprocess(data_path)
    print(f"  前處理完成，特徵矩陣維度：{df.shape}")

    print("\n▶ 分層切分 (Stratified 8:2) 並套用 SMOTENC 混合過採樣...")
    X_train, y_train, X_test, y_test = split_and_resample(df)
    print(f"  訓練集 (SMOTENC 平衡後)：{X_train.shape[0]} 筆 (正負類別 1:1)")
    print(f"  測試集 (真實原始分佈)  ：{X_test.shape[0]} 筆")

    print("\n▶ 執行 5-Fold Stratified CV 與超參數網格搜尋...")
    param_grid = {
        'criterion': ['gini'],
        'max_depth': [4, 5, 6],
        'min_samples_leaf': [2, 4, 6],
        'min_samples_split': [2, 5, 10],
        'class_weight': ['balanced', None]
    }
    grid = GridSearchCV(DecisionTreeClassifier(random_state=42), param_grid, scoring='f1', cv=5, n_jobs=-1)
    grid.fit(X_train, y_train)
    print(f"  最佳超參數組合：{grid.best_params_}")
    print(f"  CV 最佳平均 F1-Score：{grid.best_score_:.4f}")

    best_model = grid.best_estimator_

    # 獨立測試集評估
    print("\n===== 獨立測試集 (Test Set) 效能評估 =====")
    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred):.4f}")
    print(f"Recall   : {recall_score(y_test, y_pred):.4f}")
    print(f"F1-score : {f1_score(y_test, y_pred):.4f}")
    
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    print(f"AUC-ROC  : {auc(fpr, tpr):.4f}")

    # Permutation Importance
    print("\n▶ 計算特徵重要性 (Permutation Feature Importance on Test Set)...")
    perm = permutation_importance(best_model, X_test, y_test, scoring='f1', n_repeats=10, random_state=42)
    imp_df = pd.DataFrame({
        'Feature': X_test.columns,
        'Importance': perm.importances_mean
    }).sort_values(by='Importance', ascending=False)
    print(imp_df.head(5).to_string(index=False))

if __name__ == "__main__":
    main()