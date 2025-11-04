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
df = pd.read_csv('data/fraud_detection_modified.csv')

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
