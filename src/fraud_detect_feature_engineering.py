import pandas as pd
import os

# ---  time of day ---
def time_of_day(time_str):
    """Converts HH:MM:SS into time of day category."""
    hour = int(time_str.split(':')[0])
    if 0 <= hour < 3:
        return 'Midnight'
    elif 3 <= hour < 6:
        return 'Early Morning'
    elif 6 <= hour < 12:
        return 'Morning'
    elif 12 <= hour < 16:
        return 'Afternoon'
    elif 16 <= hour < 20:
        return 'Evening'
    else:
        return 'Night'

# ---  Feature Engineering  ---

def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:

    

    # checking whether customer's location matches transaction location

    df['is_location_same'] = (
        df['Transaction_Location'] == df['City'] + ', ' + df['State']
    ).astype(int)

    # checking whether branch name matches with city name

    df['is_branch_same'] = (
        df['Bank_Branch'] == df['City'] + ', branch'
    ).astype(int)

    # Grouping transaction devices
    mapping = {
        'ATM': 'Machines',
        'ATM Booth Kiosk': 'Machines',
        'Self-service Banking Machine': 'Machines',
        'POS Terminal': 'Machines',
        'POS Mobile Device': 'Machines',

        'Debit/Credit Card': 'Cards',
        'Virtual Card': 'Cards',
        'Smart Card': 'Cards',

        'Mobile Device': 'Mobile',
        'Tablet': 'Mobile',
        'POS Mobile App': 'Mobile',
        'Wearable Device': 'Mobile',

        'Web Browser': 'Online',
        'Payment Gateway Device': 'Online',
        'Banking Chatbot': 'Online',
        'Voice Assistant': 'Online',

        'Biometric Scanner': 'Auth',
        'QR Code Scanner': 'Auth',

        'Bank Branch': 'Branch',

        'Desktop/Laptop': 'Desktop'
    }
    df['Transaction_Device_Grouped'] = df['Transaction_Device'].map(mapping).fillna('Other')

    # Extracting Time of day from time
    df['Transaction_Time_of_Day'] = df['Transaction_Time'].apply(time_of_day)

    # Weekend
    df['Transaction_Date'] = pd.to_datetime(df['Transaction_Date'])
    df['is_weekend'] = (df['Transaction_Date'].dt.weekday >= 5).astype(int)

    # High ratio transactions or not
    df['amount_to_balance_ratio']=df['Transaction_Amount']/(df['Account_Balance'].replace(0,1))

   
    # Compute per-customer average transaction amount
    customer_avg = df.groupby('Customer_ID')['Transaction_Amount'].mean()

    df['customer_avg_amount'] = df['Customer_ID'].map(customer_avg)
    k = 3
    df['is_high_value_txn'] = (df['Transaction_Amount'] > df['customer_avg_amount'] * k).astype(int)

    # is new merchant 
    df['is_new_merchant'] = df.groupby('Customer_ID')['Merchant_Category'].transform(
    lambda x: (~x.duplicated()).astype(int))

    # Drop redundant cols 
    df.drop(columns=['City','State','Bank_Branch','Transaction_Location','Transaction_Date','Transaction_Time','Transaction_Device'], inplace=True)

    # Dropping unnecessary columns

    df.drop(columns=[
        'Customer_ID','Customer_Name','Transaction_Currency',
        'Customer_Contact','Customer_Email','Transaction_Description','Transaction_ID','Merchant_ID'
    ], inplace=True)

    df.to_csv('data/fraud_detection_modified.csv')
    print('file saved')

    return df



