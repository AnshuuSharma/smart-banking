
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder,OrdinalEncoder
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split, cross_validate, StratifiedKFold, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.ensemble import BalancedRandomForestClassifier, EasyEnsembleClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.utils.class_weight import compute_class_weight
from credit_risk_feature_engg import feature_engineering
import joblib
# ================== Load Data ==================
df_raw= pd.read_csv('data/credit_risk_cleaned.csv')

df=feature_engineering(df_raw) 

x = df.drop('loan_status', axis=1)
y = df['loan_status']

cat_columns = ['person_home_ownership', 'loan_intent','income_cat','age_group']
cat_columns_ordinal=['loan_grade', 'cb_person_default_on_file']
num_columns = ['person_age', 'person_income', 'person_emp_length', 'loan_amnt',
               'loan_int_rate', 'loan_percent_income', 'cb_person_cred_hist_length','interest_income_ratio','loan_int_rate','risky_loan','loan_to_emp_ratio']


ordinal_mapping = [
    ['A', 'B', 'C', 'D', 'E', 'F', 'G'],   # loan_grade
    ['N', 'Y']                             # default history
]

# Split with stratification
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42, stratify=y
)

joblib.dump(x_train, "X_train_cr.pkl")
joblib.dump(y_train, "y_train_cr.pkl")

# Preprocessing
preprocessor = ColumnTransformer(transformers=[
    ('scaling', StandardScaler(), num_columns),
    ('encoder', OneHotEncoder(drop='first'), cat_columns),
    ('ordinal',OrdinalEncoder(categories=ordinal_mapping),cat_columns_ordinal)
] , remainder='passthrough')

# Compute custom class weights
class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
class_weights_dict = {0: class_weights[0], 1: class_weights[1]}

# Ratio for XGBoost / LightGBM
scale_pos_weight = len(y_train[y_train==0]) / len(y_train[y_train==1])

# ================== Models ==================
models = {
    'linear': LogisticRegression(max_iter=1000, class_weight=class_weights_dict),
    'tree': DecisionTreeClassifier(max_depth=5, random_state=42, class_weight=class_weights_dict),
    'ensemble': RandomForestClassifier(n_estimators=100, random_state=42, class_weight=class_weights_dict),
    'balanced_rf': BalancedRandomForestClassifier(n_estimators=100, random_state=42),
    'easy_ensemble': EasyEnsembleClassifier(n_estimators=50, random_state=42),
    'xgboost': XGBClassifier(scale_pos_weight=scale_pos_weight, eval_metric='logloss', random_state=42),
    'lightgbm': LGBMClassifier(scale_pos_weight=scale_pos_weight, random_state=42)
}

# ================== Training & Evaluation ==================
smote = SMOTE(random_state=42)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

results = []

for name, model in models.items():
    # Balanced RF, EasyEnsemble, XGB, LightGBM handle imbalance -> no SMOTE
    if name in ['balanced_rf', 'easy_ensemble', 'xgboost', 'lightgbm']:
        pipeline = ImbPipeline(steps=[
            ('preprocessor', preprocessor),
            ('model', model)
        ])
    else:
        pipeline = ImbPipeline(steps=[
            ('preprocessor', preprocessor),
            ('smote', smote),
            ('model', model)
        ])

    # Cross-validation only (no repeated printing per model)
    cv_result = cross_validate(pipeline, x, y, cv=cv,
                               scoring=['accuracy','precision','recall','f1'])

    results.append({
        'name': name,
        'accuracy': cv_result['test_accuracy'].mean(),
        'precision': cv_result['test_precision'].mean(),
        'recall': cv_result['test_recall'].mean(),
        'f1_score_cv': cv_result['test_f1'].mean()
    })

# ================== Summary of All Models ==================
result_df = pd.DataFrame(results)
print("\n===== Cross Validation Results =====")
print(result_df)

# ================== Random Forest Hyperparameter Tuning ==================
print("\n===== Random Forest Hyperparameter Tuning =====")

param_grid = {
    'model__n_estimators': [100, 300, 500],
    'model__max_depth': [10, 20, None],
    'model__min_samples_split': [2, 5, 10],
    'model__min_samples_leaf': [1, 2, 4],
    'model__max_features': ['sqrt', 'log2']
}

rf_pipeline = ImbPipeline(steps=[
    ('preprocessor', preprocessor),
    ('smote', smote),
    ('model', RandomForestClassifier(random_state=42))
])

grid_search = GridSearchCV(
    rf_pipeline,
    param_grid,
    scoring='recall', 
    cv=cv,
    n_jobs=-1,
    verbose=1
)

grid_search.fit(x_train, y_train)

print("Best Parameters:", grid_search.best_params_)

# Evaluate tuned RF on test set
best_rf = grid_search.best_estimator_
y_pred_best = best_rf.predict(x_test)

print("\n===== Tuned Random Forest Performance on Test Set =====")
print("Classification Report:\n", classification_report(y_test, y_pred_best, digits=4))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_best))

# Add tuned RF results to summary
cv_result = cross_validate(best_rf, x, y, cv=cv,
                           scoring=['accuracy','precision','recall','f1'])
result_df = pd.concat([result_df, pd.DataFrame([{
    'name': 'rf_tuned',
    'accuracy': cv_result['test_accuracy'].mean(),
    'precision': cv_result['test_precision'].mean(),
    'recall': cv_result['test_recall'].mean(),
    'f1_score_cv': cv_result['test_f1'].mean()
}])], ignore_index=True)

joblib.dump(preprocessor, 'preprocessor.pkl')
joblib.dump(pipeline, 'xgb_pipeline.pkl')


print("\n===== Final Summary (including tuned RF) =====")
print(result_df)
