import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score,mean_squared_error
import joblib

df=pd.read_csv('data/digital_wallet_ltv_dataset.csv')
print(df.columns)

df=df.drop(['Customer_ID','Location','Income_Level'],axis=1)
print(df.columns)

x=df.drop('LTV',axis=1)
y=df['LTV']

numerical_cols=['Age','Total_Transactions', 'Avg_Transaction_Value',
       'Max_Transaction_Value', 'Min_Transaction_Value', 'Total_Spent',
       'Active_Days', 'Last_Transaction_Days_Ago', 'Loyalty_Points_Earned',
       'Referral_Count', 'Cashback_Received','Support_Tickets_Raised',
       'Issue_Resolution_Time', 'Customer_Satisfaction_Score']
categorical_cols=['App_Usage_Frequency',
       'Preferred_Payment_Method']

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)

preprocessor=ColumnTransformer(transformers=[
        ('scaler',StandardScaler(),numerical_cols),
        ('encoder',OneHotEncoder(drop='first',handle_unknown='ignore'),categorical_cols)
])

models={
    'linear':LinearRegression(),
    'tree':DecisionTreeRegressor(max_depth=5,random_state=42),
    'ensemble':RandomForestRegressor(n_estimators=100,max_depth=5,random_state=42)
}
result=[]

for name , model in models.items():
    pipeline=Pipeline(steps=[
        ('preprocessor',preprocessor),
        ('model',model)
    ])

    pipeline.fit(x_train,y_train)
    y_pred=pipeline.predict(x_test)

    mse=mean_squared_error(y_test,y_pred)
    r2=r2_score(y_test,y_pred)
    
    result.append({
        'model':name,
        'mse':mse,
        'r2_score':r2
    })

result_df=pd.DataFrame(result)
print(result_df)

joblib.dump(preprocessor, 'preprocessor.pkl')

# Save train-test data
x_train.to_csv('x_train.csv', index=False)
x_test.to_csv('x_test.csv', index=False)
y_train.to_csv('y_train.csv', index=False)
y_test.to_csv('y_test.csv', index=False) 