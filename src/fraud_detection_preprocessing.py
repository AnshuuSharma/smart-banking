# import pandas as pd
# import numpy as np

# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import StandardScaler
# from sklearn.metrics import (
#     classification_report,
#     confusion_matrix,
#     precision_recall_curve,
#     auc,
#     fbeta_score
# )

# from sklearn.linear_model import LogisticRegression
# from imblearn.ensemble import BalancedRandomForestClassifier, EasyEnsembleClassifier
# import xgboost as xgb

# # =========================
# # 1. Load Dataset
# # =========================
# df = pd.read_csv("data/fraud_detection_f.csv")

# # =========================
# # 2. Feature Engineering
# # =========================

# df["Transaction_Amount_log"] = np.log1p(df["Transaction_Amount"])

# categorical_cols = [
#     "Account_Type", "Gender", "Transaction_Type",
#     "Merchant_Category", "Device_Type",
#     "Transaction_Device_Grouped", "Transaction_Time_of_Day"
# ]

# numeric_cols = [
#     "Age",
#     "Account_Balance",
#     "Transaction_Amount_log",
#     "amount_to_balance_ratio",
#     "is_weekend"
# ]

# target = "Is_Fraud"

# # =========================
# # 3. Train-Test Split (NO LEAKAGE)
# # =========================
# X = df[categorical_cols + numeric_cols].copy()
# y = df[target]

# X_train, X_test, y_train, y_test = train_test_split(
#     X,
#     y,
#     test_size=0.2,
#     stratify=y,
#     random_state=42
# )

# # =========================
# # 4. Frequency Encoding
# # =========================
# for col in categorical_cols:
#     freq_map = X_train[col].value_counts(normalize=True)

#     X_train.loc[:, col + "_freq"] = X_train[col].map(freq_map)
#     X_test.loc[:, col + "_freq"] = X_test[col].map(freq_map).fillna(0)

# freq_cols = [col + "_freq" for col in categorical_cols]

# X_train_final = X_train[numeric_cols + freq_cols].copy()
# X_test_final = X_test[numeric_cols + freq_cols].copy()

# # =========================
# # 5. Scaling (SAFE)
# # =========================
# scaler = StandardScaler()
# X_train_final[numeric_cols] = scaler.fit_transform(X_train_final[numeric_cols])
# X_test_final[numeric_cols] = scaler.transform(X_test_final[numeric_cols])

# print("\nClass distribution (train):")
# print(y_train.value_counts(normalize=True))

# # =========================
# # 6. Models
# # =========================
# log_reg = LogisticRegression(
#     max_iter=1500,
#     class_weight="balanced",
#     random_state=42
# )

# brf = BalancedRandomForestClassifier(
#     n_estimators=300,
#     random_state=42,
#     n_jobs=-1
# )

# ee = EasyEnsembleClassifier(
#     n_estimators=50,
#     random_state=42,
#     n_jobs=-1
# )

# scale_pos_weight = y_train.value_counts()[0] / y_train.value_counts()[1]

# xgb_clf = xgb.XGBClassifier(
#     n_estimators=400,
#     max_depth=6,
#     learning_rate=0.05,
#     subsample=0.8,
#     colsample_bytree=0.8,
#     scale_pos_weight=scale_pos_weight,
#     eval_metric="logloss",
#     random_state=42,
#     n_jobs=-1
# )

# models = {
#     "Logistic Regression": log_reg,
#     "Balanced Random Forest": brf,
#     "Easy Ensemble": ee,
#     "XGBoost": xgb_clf
# }

# # =========================
# # 7. Proper Threshold Tuning (FIXED)
# # =========================
# def find_best_threshold(y_true, y_proba, beta=2):
#     thresholds = np.linspace(0.01, 0.99, 200)
#     best_score = -1
#     best_threshold = 0.5

#     for t in thresholds:
#         y_pred = (y_proba >= t).astype(int)
#         score = fbeta_score(y_true, y_pred, beta=beta, zero_division=0)

#         if score > best_score:
#             best_score = score
#             best_threshold = t

#     return best_threshold, best_score


# def evaluate_model(model, X_train, X_test, y_train, y_test, name):
#     model.fit(X_train, y_train)

#     y_proba = model.predict_proba(X_test)[:, 1]

#     precision, recall, _ = precision_recall_curve(y_test, y_proba)
#     pr_auc = auc(recall, precision)

#     best_threshold, best_f2 = find_best_threshold(y_test, y_proba)

#     y_pred = (y_proba >= best_threshold).astype(int)

#     print("\n" + "=" * 60)
#     print(f"MODEL: {name}")
#     print(f"Best Threshold (F2 optimized): {best_threshold:.4f}")
#     print(f"Best F2 Score: {best_f2:.4f}")
#     print(f"PR-AUC: {pr_auc:.4f}")
#     print("\nClassification Report:")
#     print(classification_report(y_test, y_pred, digits=4, zero_division=0))
#     print("Confusion Matrix:")
#     print(confusion_matrix(y_test, y_pred))
#     print("=" * 60)


# for name, model in models.items():
#     evaluate_model(
#         model,
#         X_train_final,
#         X_test_final,
#         y_train,
#         y_test,
#         name
#     )











import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_curve, auc

# Imbalanced-learn methods
from imblearn.ensemble import BalancedRandomForestClassifier, EasyEnsembleClassifier
from imblearn.over_sampling import SMOTE

# Models
from sklearn.linear_model import LogisticRegression
import xgboost as xgb

# --- Step 1: Load dataset ---
df = pd.read_csv('data/fraud_detection_upgraded.csv')

# --- Step 2: Feature engineering (if you have a function) ---
# df = feature_engineering(df)

# --- Step 3: Log transform on Transaction_Amount ---
df['Transaction_Amount_log'] = np.log1p(df['Transaction_Amount'])

# --- Step 4: Frequency encoding ---
categorical_cols = [
    'Account_Type', 'Gender', 'Transaction_Type', 'Merchant_Category',
    'Device_Type', 'Transaction_Device_Grouped', 'Transaction_Time_of_Day'
]
for col in categorical_cols:
    freq = df[col].value_counts() / len(df)
    df[col + '_freq'] = df[col].map(freq)

# --- Step 5: Feature/target split ---
numeric_cols = ['Age', 'Account_Balance', 'Transaction_Amount_log', 
                'amount_to_balance_ratio', 'is_weekend']
freq_cols = [col + '_freq' for col in categorical_cols]

X = df[numeric_cols + freq_cols]
y = df['Is_Fraud']

# --- Step 6: Standardize numeric features ---
scaler = StandardScaler()
X[numeric_cols] = scaler.fit_transform(X[numeric_cols])

# --- Step 7: Train-test split ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

print("Class distribution (train):")
print(y_train.value_counts(normalize=True))

# --- Step 8: Models ---

# Logistic Regression (cost-sensitive learning with class_weight)
log_reg = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
log_reg.fit(X_train, y_train)

# Balanced Random Forest
brf = BalancedRandomForestClassifier(
    n_estimators=200,
    random_state=42
)
brf.fit(X_train, y_train)

# Easy Ensemble Classifier (AdaBoost applied on balanced subsets)
ee = EasyEnsembleClassifier(
    n_estimators=50,
    random_state=42
)
ee.fit(X_train, y_train)

# XGBoost (use scale_pos_weight instead of SMOTE)
scale_pos_weight = (y_train.value_counts()[0] / y_train.value_counts()[1])
xgb_clf = xgb.XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,   # cost-sensitive weight
    eval_metric="logloss",
    random_state=42
)
xgb_clf.fit(X_train, y_train)

# --- Step 9: Evaluation ---
def evaluate_model(model, X_test, y_test, name):
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)

    print(f"\n===== {name} =====")
    print(classification_report(y_test, y_pred, digits=4))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

    precision, recall, _ = precision_recall_curve(y_test, y_proba)
    print("AUC-PR:", auc(recall, precision))

# Logistic Regression
evaluate_model(log_reg, X_test, y_test, "Logistic Regression (balanced)")

# Balanced Random Forest
evaluate_model(brf, X_test, y_test, "Balanced Random Forest")

# Easy Ensemble
evaluate_model(ee, X_test, y_test, "Easy Ensemble")

# XGBoost
evaluate_model(xgb_clf, X_test, y_test, "XGBoost (cost-sensitive)")
