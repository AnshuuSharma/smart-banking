CREATE DATABASE IF NOT EXISTS smart_banking;
USE smart_banking;

CREATE TABLE IF NOT EXISTS customer_lifetime_value_raw (
    Customer_ID VARCHAR(15) PRIMARY KEY,
    Age SMALLINT,
    Total_Transactions INT,
    Avg_Transaction_Value DECIMAL(12 , 2 ),
    Max_Transaction_Value DECIMAL(12 , 2 ),
    Min_Transaction_Value DECIMAL(12 , 2 ),
    Total_Spent DECIMAL(12 , 2 ),
    Active_Days INT,
    Last_Transaction_Days_Ago INT,
    Loyalty_Points_Earned INT,
    Referral_Count INT,
    Cashback_Received DECIMAL(12 , 2 ),
    App_Usage_Frequency VARCHAR(10),
    Preferred_Payment_Method VARCHAR(20),
    Support_Tickets_Raised INT,
    Issue_Resolution_Time DECIMAL(6 , 2 ),
    Customer_Satisfaction_Score INT
);

CREATE TABLE IF NOT EXISTS credit_risk_raw(
    customer_id varchar(20),
    person_income INT,
    person_home_ownership VARCHAR(20),
    person_emp_length FLOAT,
    loan_intent VARCHAR(50),
    loan_grade VARCHAR(10),
    loan_amnt INT,
    loan_int_rate FLOAT,
    loan_percent_income FLOAT,
    cb_person_default_on_file VARCHAR(10),
    cb_person_cred_hist_length INT,
    Foreign key(customer_id) references customer_lifetime_value_raw(Customer_ID)
    );

    
INSERT INTO customer_lifetime_value_raw
(Customer_ID,Age,Total_Transactions,Avg_Transaction_Value,Max_Transaction_Value,Min_Transaction_Value,Total_Spent,Active_Days,Last_Transaction_Days_Ago,Loyalty_Points_Earned,Referral_Count,Cashback_Received,App_Usage_Frequency,Preferred_Payment_Method,Support_Tickets_Raised,Issue_Resolution_Time,Customer_Satisfaction_Score)
VALUES
('cust_01', 47, 308, 1736.13, 3838.52, 1008.02, 534728.04, 278, 3, 724, 4, 20563.62, 'Monthly', 'Credit Card', 3, 4.54, 6),
('cust_02', 21, 432, 802.47, 2195.87, 484.14, 346667.04, 45, 10, 3169, 19, 9769.15, 'Daily', 'Wallet Balance', 6, 3.75, 4),
('cust_03', 67, 76, 1140.66, 2312.96, 582.88, 86690.16, 189, 32, 4049, 9, 1257.37, 'Daily', 'Wallet Balance', 6, 6.31, 6),
('cust_04', 20, 225, 581.14, 1137.82, 305.44, 130756.5, 238, 43, 1025, 16, 1722.99, 'Monthly', 'Credit Card', 8, 12.48, 5),
('cust_05', 55, 483, 577.01, 1181.81, 308.45, 278695.83, 283, 26, 1313, 8, 10311.29, 'Daily', 'Wallet Balance', 4, 11.08, 10),
('cust_06', 59, 221, 1124.54, 2304.5, 668.91, 248523.34, 265, 39, 503, 3, 9555.25, 'Daily', 'Credit Card', 7, 8.03, 5),
('cust_07', 25, 82, 1021.64, 2962.91, 885.68, 83774.48, 221, 33, 3457, 1, 3284.88, 'Monthly', 'Wallet Balance', 2, 7.98, 6),
('cust_08', 22, 243, 415.84, 1189.1, 242.62, 101049.12, 220, 17, 4919, 7, 2403.34, 'Daily', 'UPI', 7, 1.69, 10),
('cust_09', 37, 268, 404.74, 903.05, 207.32, 108470.32, 189, 51, 2876, 4, 2818.3, 'Daily', 'Wallet Balance', 8, 5.32, 9),
('cust_10', 34, 100, 50.0, 200.0, 12.0, 5000.0, 280, 7, 1400, 3, 160.0, 'Daily', 'Credit Card', 1, 3, 9);


INSERT INTO credit_risk_raw
(customer_id, person_income, person_home_ownership, person_emp_length, loan_intent, loan_grade, loan_amnt, loan_int_rate, loan_percent_income, cb_person_default_on_file, cb_person_cred_hist_length)
VALUES
('cust_01', 139834, 'OWN', 37, 'MEDICAL', 'A', 9047, 6.38, 0.06, 'N', 34),
('cust_02', 94297, 'MORTGAGE', 31, 'MEDICAL', 'E', 72942, 16.09, 0.77, 'N', 33),
('cust_03', 67622, 'OTHER', 39, 'VENTURE', 'F', 270811, 8.77, 4.00, 'N', 35),
('cust_04', 84617, 'MORTGAGE', 39, 'PERSONAL', 'F', 247988, 16.84, 2.93, 'N', 19),
('cust_05', 101417, 'MORTGAGE', 24, 'HOMEIMPROVEMENT', 'F', 154182, 19.25, 1.52, 'Y', 11),
('cust_06', 110407, 'RENT', 1, 'EDUCATION', 'G', 405451, 5.16, 3.67, 'N', 4),
('cust_07', 46619, 'MORTGAGE', 40, 'PERSONAL', 'F', 257291, 12.22, 5.52, 'Y', 21),
('cust_08', 51498, 'RENT', 30, 'EDUCATION', 'G', 419195, 6.84, 8.14, 'N', 24),
('cust_09', 44838, 'RENT', 33, 'HOMEIMPROVEMENT', 'F', 232086, 10.85, 5.18, 'N', 40),
('cust_10', 40074, 'RENT', 17, 'PERSONAL', 'E', 73827, 8.65, 1.84, 'N', 0);
