# ***************** XG BOOST ************************

import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from xgboost import XGBClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.metrics import classification_report, confusion_matrix
import sys
import joblib

# ================== Import Feature Engineering ==================
sys.path.append("src")
from credit_risk_feature_engg import feature_engineering

# ================== Load Data ==================
df_raw = pd.read_csv('data/credit_risk_cleaned.csv')
df = feature_engineering(df_raw)

x = df.drop('loan_status', axis=1)
y = df['loan_status']

cat_columns = ['person_home_ownership', 'loan_intent', 'income_cat', 'age_group']
cat_columns_ordinal = ['loan_grade', 'cb_person_default_on_file']
num_columns = [
    'person_age', 'person_income', 'person_emp_length', 'loan_amnt',
    'loan_int_rate', 'loan_percent_income', 'cb_person_cred_hist_length',
    'interest_income_ratio', 'loan_int_rate', 'risky_loan', 'loan_to_emp_ratio'
]

ordinal_mapping = [
    ['A', 'B', 'C', 'D', 'E', 'F', 'G'],   # loan_grade
    ['N', 'Y']                             # default history
]

# ================== Train-Test Split ==================
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42, stratify=y
)

# ================== Preprocessor ==================
preprocessor = ColumnTransformer(transformers=[
    ('scaling', StandardScaler(), num_columns),
    ('encoder', OneHotEncoder(drop='first', sparse_output=False,handle_unknown='ignore'), cat_columns),
    ('ordinal', OrdinalEncoder(categories=ordinal_mapping,handle_unknown='ignore'), cat_columns_ordinal)
])

# ================== XGBoost Model ==================
scale_pos_weight = len(y_train[y_train == 0]) / len(y_train[y_train == 1])

xgb_model = XGBClassifier(
    scale_pos_weight=scale_pos_weight,
    eval_metric='logloss',
    use_label_encoder=False,
    random_state=42
)

# ================== Pipeline ==================
pipeline = ImbPipeline(steps=[
    ('preprocessor', preprocessor),
    ('model', xgb_model)
])

# ================== Cross-Validation ==================
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

cv_result = cross_validate(
    pipeline, x_train, y_train, cv=cv,
    scoring=['accuracy', 'precision', 'recall', 'f1']
)

print("\n===== XGBoost Cross-Validation Results =====")
print(f"Accuracy: {cv_result['test_accuracy'].mean():.4f}")
print(f"Precision: {cv_result['test_precision'].mean():.4f}")
print(f"Recall: {cv_result['test_recall'].mean():.4f}")
print(f"F1-score: {cv_result['test_f1'].mean():.4f}")

# ================== Train on Full Training Set ==================
pipeline.fit(x_train, y_train)

# ================== Evaluate on Test Set ==================
y_pred = pipeline.predict(x_test)
print("\n===== XGBoost Test Set Performance =====")
print(classification_report(y_test, y_pred, digits=4))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# ================== Predict Probabilities ==================
y_proba = pipeline.predict_proba(x_test)
credit_risk_percentage = y_proba[:, 1] * 100  # probability of being high-risk

results_df = pd.DataFrame({
    "Customer_ID": x_test.index,
    "Predicted_Label": y_pred,
    "Credit_Risk_Percentage": credit_risk_percentage.round(2)
})

print("\n===== Predictions with Risk Percentage =====")
print(results_df.head(10))

# ================== Save Results ==================
results_df.to_csv("credit_risk_predictions.csv", index=False)
print("\nPredictions with probabilities saved as 'credit_risk_predictions.csv'")

# ================== Save Preprocessor & Final Model ==================
joblib.dump(preprocessor, 'preprocessor.pkl')
joblib.dump(pipeline, 'credit_risk_xgb_model.pkl')

print("\nPreprocessor saved as 'preprocessor.pkl'")
print("Trained XGBoost model saved as 'credit_risk_xgb_model.pkl'")













# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
# %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%


# import pandas as pd
# from sklearn.compose import ColumnTransformer
# from sklearn.preprocessing import OneHotEncoder
# from sklearn.pipeline import Pipeline
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score, confusion_matrix,classification_report

# # Load dataset
# df = pd.read_csv('data/credit_risk_cleaned.csv')

# X = df.drop('loan_status', axis=1)
# y = df['loan_status']

# cat_columns = ['person_home_ownership', 'loan_intent', 'loan_grade', 'cb_person_default_on_file']
# num_columns = ['person_age', 'person_income', 'person_emp_length', 
#                'loan_amnt', 'loan_int_rate', 'loan_percent_income', 
#                'cb_person_cred_hist_length']

# # Split data
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# # Preprocessor (only encoding categorical columns, no scaling)
# rf_preprocessor = ColumnTransformer(transformers=[
#     ('encoder', OneHotEncoder(drop='first'), cat_columns)
# ], remainder='passthrough')

# # Random Forest pipeline
# rf_pipeline = Pipeline(steps=[
#     ('preprocessor', rf_preprocessor),
#     ('model', RandomForestClassifier(n_estimators=200,class_weight='balanced' ,random_state=42))
# ])

# # Train
# rf_pipeline.fit(X_train, y_train)

# # Predict
# y_pred = rf_pipeline.predict(X_test)

# # Evaluation
# print("Accuracy:", accuracy_score(y_test, y_pred))
# print("Precision:", precision_score(y_test, y_pred))
# print("Recall:", recall_score(y_test, y_pred))
# print("F1 Score:", f1_score(y_test, y_pred))
# print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# ######################################################################################################
# ######################################################################################################



# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# from sklearn.compose import ColumnTransformer
# from sklearn.preprocessing import OneHotEncoder
# from imblearn.over_sampling import SMOTE
# from imblearn.pipeline import Pipeline as ImbPipeline
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import (
#     accuracy_score, f1_score, recall_score, precision_score, 
#     confusion_matrix, classification_report, roc_auc_score, 
#     precision_recall_curve
# )
# from xgboost import XGBClassifier

# # Load dataset
# df = pd.read_csv('data/credit_risk_cleaned.csv')

# X = df.drop('loan_status', axis=1)
# y = df['loan_status']

# cat_columns = ['person_home_ownership', 'loan_intent', 'loan_grade', 'cb_person_default_on_file']
# num_columns = ['person_age', 'person_income', 'person_emp_length', 
#                'loan_amnt', 'loan_int_rate', 'loan_percent_income', 
#                'cb_person_cred_hist_length']

# # Split data (stratified to maintain class balance)
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.2, random_state=42, stratify=y
# )

# # Preprocessor
# xgb_preprocessor = ColumnTransformer(transformers=[
#     ('encoder', OneHotEncoder(drop='first'), cat_columns)
# ], remainder='passthrough')

# # Pipeline with SMOTE + XGBoost
# xgb_pipeline = ImbPipeline(steps=[
#     ('preprocessor', xgb_preprocessor),
#     ('smote', SMOTE(random_state=42)),
#     ('model', XGBClassifier(
#         n_estimators=300,
#         max_depth=5,
#         learning_rate=0.05,
#         subsample=0.8,
#         colsample_bytree=0.8,
#         scale_pos_weight=3,   # adjust based on imbalance ratio
#         eval_metric='logloss',
#         random_state=42,
#         use_label_encoder=False
#     ))
# ])

# # Train
# xgb_pipeline.fit(X_train, y_train)

# # Predict probabilities
# y_proba = xgb_pipeline.predict_proba(X_test)[:, 1]

# # Default threshold (0.5)
# y_pred_default = (y_proba >= 0.5).astype(int)

# print("=== Default Threshold (0.5) ===")
# print("Accuracy:", accuracy_score(y_test, y_pred_default))
# print("Precision:", precision_score(y_test, y_pred_default))
# print("Recall:", recall_score(y_test, y_pred_default))
# print("F1 Score:", f1_score(y_test, y_pred_default))
# print("ROC AUC:", roc_auc_score(y_test, y_proba))
# print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_default))
# print(classification_report(y_test, y_pred_default))

# # Custom threshold (example: 0.35)
# threshold = 0.35
# y_pred_custom = (y_proba >= threshold).astype(int)

# print("\n=== Custom Threshold (0.35) ===")
# print("Accuracy:", accuracy_score(y_test, y_pred_custom))
# print("Precision:", precision_score(y_test, y_pred_custom))
# print("Recall:", recall_score(y_test, y_pred_custom))
# print("F1 Score:", f1_score(y_test, y_pred_custom))
# print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_custom))
# print(classification_report(y_test, y_pred_custom))

# # Precision-Recall Curve
# precisions, recalls, thresholds = precision_recall_curve(y_test, y_proba)

# plt.figure(figsize=(8,6))
# plt.plot(thresholds, precisions[:-1], label="Precision")
# plt.plot(thresholds, recalls[:-1], label="Recall")
# plt.axvline(x=0.35, color="red", linestyle="--", label="Chosen Threshold (0.35)")
# plt.xlabel("Threshold")
# plt.ylabel("Score")
# plt.title("Precision-Recall vs Threshold")
# plt.legend()
# plt.grid()
# plt.show()
