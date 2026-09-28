import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTENC

def load_and_preprocess(filepath: str) -> pd.DataFrame:
    """資料清洗、型態修正與服務特徵整合"""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"找不到資料集檔案：{filepath}")
        
    df = pd.read_csv(filepath)
    
    # 1. 缺失值處理：tenure 為 0 之新用戶 TotalCharges 填補 0.0
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'].replace(' ', np.nan), errors='coerce').fillna(0.0)
    
    # 2. 類別二元編碼
    df['gender'] = df['gender'].map({'Male': 1, 'Female': 0})
    df['Partner'] = df['Partner'].map({'Yes': 1, 'No': 0})
    df['Dependents'] = df['Dependents'].map({'Yes': 1, 'No': 0})
    df['PhoneService'] = df['PhoneService'].map({'Yes': 1, 'No': 0})
    df['PaperlessBilling'] = df['PaperlessBilling'].map({'Yes': 1, 'No': 0})
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

    # 3. 多類別編碼
    df['MultipleLines'] = df['MultipleLines'].map({'No phone service': 0, 'No': 1, 'Yes': 2})
    df['InternetService'] = df['InternetService'].map({'No': 0, 'DSL': 1, 'Fiber optic': 2})
    df['Contract'] = df['Contract'].map({'Month-to-month': 0, 'One year': 1, 'Two year': 2}).fillna(2)
    df['PaymentMethod'] = df['PaymentMethod'].map({
        'Electronic check': 0, 'Mailed check': 1, 
        'Bank transfer (automatic)': 2, 'Credit card (automatic)': 3
    })

    for col in ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']:
        df[col] = df[col].map({'No internet service': 2, 'No': 0, 'Yes': 1})

    # 4. 特徵合併與降維
    def combine_multiple_lines(row):
        if row['PhoneService'] == 0:
            return 0
        return 1 if row['MultipleLines'] == 1 else 2

    def combine_internet_services(row):
        if row['InternetService'] == 0:
            return 0
        added_services = [row['OnlineSecurity'], row['OnlineBackup'], row['DeviceProtection'], 
                          row['TechSupport'], row['StreamingTV'], row['StreamingMovies']]
        has_added = any(s == 1 for s in added_services)
        if row['InternetService'] == 1:
            return 2 if has_added else 1
        elif row['InternetService'] == 2:
            return 4 if has_added else 3
        return 0

    df['New_MultipleLines'] = df.apply(combine_multiple_lines, axis=1)
    df['New_InternetService'] = df.apply(combine_internet_services, axis=1)

    # 5. 移除已整合之冗餘維度
    drop_cols = ['customerID', 'PhoneService', 'MultipleLines', 'InternetService', 
                 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 
                 'StreamingTV', 'StreamingMovies']
    df = df.drop(columns=[col for col in drop_cols if col in df.columns])
    
    return df

def split_and_resample(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """分層切分 (Stratified Split) 與 SMOTENC 混合過採樣"""
    X = df.drop('Churn', axis=1)
    y = df['Churn']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    binary_features = ['gender', 'SeniorCitizen', 'Partner', 'Dependents', 'PaperlessBilling']
    multi_class_features = ['New_MultipleLines', 'New_InternetService', 'Contract', 'PaymentMethod']
    categorical_idx = [X_train.columns.get_loc(col) for col in (binary_features + multi_class_features)]

    smote_nc = SMOTENC(categorical_features=categorical_idx, random_state=random_state)
    X_train_res, y_train_res = smote_nc.fit_resample(X_train, y_train)

    # 確保回傳維持 DataFrame 格式與原始欄位名稱
    if not isinstance(X_train_res, pd.DataFrame):
        X_train_res = pd.DataFrame(X_train_res, columns=X_train.columns)
    if not isinstance(y_train_res, pd.Series):
        y_train_res = pd.Series(y_train_res, name='Churn')

    return X_train_res, y_train_res, X_test, y_test