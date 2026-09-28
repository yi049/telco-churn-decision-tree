# 📊 Telco Customer Churn Prediction & Interpretable Mining Pipeline
> 基於 SMOTENC 混合採樣、CART 決策樹調校與特徵歸因之端到端客戶流失預測系統

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.0%2B-orange.svg)](https://scikit-learn.org/)
[![Imbalanced-Learn](https://img.shields.io/badge/Imbalanced--Learn-SMOTENC-green.svg)](https://imbalanced-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)](LICENSE)

---

## 專案概述

在訂閱制商業模式中，客戶流失（Churn）會直接侵蝕營收基礎。本專案使用 Kaggle 的 IBM Telco Customer Churn 資料集（共 7,043 筆觀測值、21 項原始變數），建立具備**高可解釋性**、**抗不平衡**的決策樹分類模型。

本專案不僅著眼於單純的預測準確度，更專注於：
1. **業務特徵整併、清洗**：整合重複性高與共線性高的服務欄位，降維提升模型訊噪比。
2. **混合特徵過採樣 (SMOTENC)**：避免傳統 SMOTE 線性內插生成無意義類別值，兼顧數值與類別分佈合理性。
3. **分層交叉驗證與超參數尋優**：採用 Stratified 5-Fold 搭配 GridSearchCV，以 $F_1\text{-score}$ 為主要指標平衡 Precision 、 Recall。
4. **雙重特徵重要性分析**：結合 Gini Impurity 與 Permutation Feature Importance，提煉核心流失規則並推導策略建議。

---

## 系統流程

```mermaid
flowchart TD
    A["原始資料 (7,043 筆)<br/>telecom_customer_churn.csv"] --> B["特徵前處理與降維<br/>• 新入網補 0 (tenure=0)<br/>• 服務特徵合成降維"]
    B --> C["分層切分 (Stratified Split 8:2)<br/>Train: 5,634 筆 | Test: 1,409 筆"]
    
    subgraph S1 ["訓練階段 (In-Memory Processing)"]
        C --> D["SMOTENC 混合特徵過採樣<br/>類別/連續特徵分流處理 (達 1:1 平衡)"]
        D --> E["Stratified 5-Fold CV<br/>+ GridSearchCV 超參數優化"]
        E --> F["最佳 CART 決策樹擬合<br/>max_depth=6, min_samples_leaf=4"]
    end

    subgraph S2 ["測試與歸因階段 (Strict Generalization)"]
        C --> G["獨立測試集 (保持原始分佈)"]
        F --> H["獨立測試集驗證<br/>Recall 72.19% | AUC 0.81"]
        G --> H
        H --> I["模型解釋與特徵歸因<br/>• Gini Impurity (Train)<br/>• Permutation Importance (Test)"]
    end
```

---

## 技術細節

### 1. 特徵工程
- **TotalCharges 缺失值處理**：深入檢查發現 11 筆缺失值 `tenure` 皆為 0（當月新入網用戶），針對業務邏輯補 0，避免無端刪除樣本。
- **特徵壓縮**：
  - 合併 `PhoneService` 、 `MultipleLines` 為 `New_MultipleLines`。
  - 將 6 項加值服務（網路安全、備份、防毒、技術支援、串流等）與 `InternetService` 關聯分析後，合併為複合指標 `New_InternetService`，降低模型過擬合風險。

### 2. 混合型資料不平衡處理 (SMOTENC)
- 原始訓練集中流失比例嚴重失衡（Churn 0 : Churn 1 ≈ 73% : 27%）。
- 採用 **SMOTENC (Synthetic Minority Over-sampling Technique for Nominal and Continuous)**：
  - **連續特徵**（`tenure`, `MonthlyCharges`, `TotalCharges`）：採線性內插保留數值合理性。
  - **類別特徵**（合約、付款方式等）：以近鄰投票賦值，避免插值出無定義的小數類別。
- 採樣後訓練集正負樣本達到 1:1 平衡（各 4,139 筆）。

### 3. 模型超參數調校與交叉驗證
使用 `StratifiedKFold` 確保各折正負比一致，並以 `GridSearchCV(scoring='f1', cv=5)` 鎖定核心參數：
- `criterion='gini'`
- `max_depth=6`（限制樹深度，防止過採樣引發之過擬合）
- `min_samples_leaf=4`（提升葉節點樣本數，抵抗合成數據雜訊）
- `class_weight='balanced'`

---

## 實驗結果、評估

在客戶流失預測情境中，**漏判流失客戶的成本遠高於誤判留存客戶**，因此本專案優先著重在 **Recall** 、 **$F_1\text{-score}$** 的平衡。

| 評估階段 / 模型 | Accuracy | Precision | Recall | F1-Score | AUC-ROC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline 決策樹 (未調參/未平衡)** | 0.7147 | 0.4689 | 0.5642 | 0.5121 | - |
| **Stratified 5-Fold CV (驗證平均)** | 0.7866 | 0.7804 | 0.7977 | 0.7888 | 0.7872 |
| **最佳模型：測試集 (Test Set)** | **0.7353** | **0.5009** | **0.7219** | **0.5915** | **0.8100** |

> **指標洞察**：
> - 經過 SMOTENC 與超參數正則化後，獨立測試集之 **Recall 從 0.5642 提升至 0.7219**，能成功攔截 72% 以上的潛在流失客戶。
> - 測試集 AUC 達到 **0.81**，顯示模型在不同決策門檻下皆保有穩健的判別力。

<p align="center">
  <img src="figures/roc_curve.png" width="450" alt="ROC Curve"/>
</p>

---

## 模型解釋性發現

透過 **Impurity-based (Train Set)** 、 **Permutation Feature Importance (Test Set)** 交叉比對，萃取關鍵流失維度：

1. **合約型態 (Contract)**：為決策樹第一層根節點分裂條件，對 $F_1\text{-score}$ 影響幅度居冠。月租型（Month-to-month）為最高流失群體。
2. **在網時長 (tenure)**：入網前 1~5 個月為流失危險期；留存超過 24 個月後流失曲線顯著平緩。
3. **網際網路架構 (New_InternetService) & 費用**：光纖高費用族群在缺乏加值服務綁定時，價格彈性極高，流失動機顯著增加。

<p align="center">
  <img src="figures/Permutation Feature Importence.png" width="700" alt="Permutation Feature Importance"/>
  <br/>
  <em>圖：測試集 Permutation Feature Importance 分析結果</em>
</p>

<p align="center">
  <img src="figures/decision_tree.png" width="850" alt="Decision Tree Structure"/>
  <br/>
  <em>圖：最佳 CART 決策樹拓撲與分裂路徑</em>
</p>

---

## 📂 專案目錄結構 (Repository Structure)

```text
├── data/
│   └── telecom_customer_churn.csv   # Kaggle 原始公開資料集
├── src/
│   ├── pipeline.py                 # 資料清洗、特徵工程、切分與採樣模組
│   └── main.py                     # 端到端調參、評估與特徵歸因主程式
├── requirements.txt                 # 專案環境相依清單
├── .gitignore                       # 忽略暫存快取
└── README.md                        # 專案完整說明文件
```

---

## Quick Start

### 1. 環境配置

```bash
git clone https://github.com/yi049/telco-churn-decision-tree.git
cd telco-churn-decision-tree
pip install -r requirements.txt
```

### 2.  執行訓練、評估

```bash
python src/main.py
```
