
import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import os

# --- Load train-test data ---
x_train = pd.read_csv('../src/training_testing_linear/x_train.csv')
x_test = pd.read_csv('../src/training_testing_linear/x_test.csv')
y_train = pd.read_csv('../src/training_testing_linear/y_train.csv')
y_test = pd.read_csv('../src/training_testing_linear/y_test.csv')



y_train = y_train.squeeze()
y_test = y_test.squeeze()

# --- Load preprocessor ---
preprocessor = joblib.load('../src/training_testing_linear/preprocessor.pkl')

# ---pipeline with Linear Regression ---
pipeline_lr = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', LinearRegression())
])

# --- Train ---
pipeline_lr.fit(x_train, y_train)

# --- Predict---
y_pred = pipeline_lr.predict(x_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Linear Regression -> MSE: {mse:.5f}, R2: {r2:.5f}")


feature_names = list(preprocessor.transformers_[0][2]) + \
                list(preprocessor.named_transformers_['encoder'].get_feature_names_out())
coefficients = pipeline_lr.named_steps['regressor'].coef_
coef_df = pd.DataFrame({'Feature': feature_names, 'Coefficient': coefficients})
# print(coef_df)


project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
save_path = os.path.join(project_root, 'models', 'linear_regression_pipeline.pkl')


os.makedirs(os.path.dirname(save_path), exist_ok=True)

joblib.dump(pipeline_lr, save_path)
