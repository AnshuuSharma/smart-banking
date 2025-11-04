import pandas as pd

def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """Apply feature engineering for credit risk dataset."""
    
    # --- Derived Features ---
    df["interest_income_ratio"] = (df["loan_int_rate"] * df["loan_amnt"]) / df["person_income"]
    df["cred_hist_age_ratio"] = df["cb_person_cred_hist_length"] / df["person_age"]
    df["loan_to_emp_ratio"] = df["loan_amnt"] / (df["person_emp_length"] + 1)
    df["risky_loan"] = ((df["loan_int_rate"] > 15) & (df["loan_percent_income"] > 0.3)).astype(int)
    
    # --- Binning ---
    df["income_cat"] = pd.cut(df["person_income"], bins=[0, 30000, 70000, 150000], labels=["Low", "Medium", "High"])
    df["age_group"] = pd.cut(df["person_age"], bins=[18, 30, 55, 100], labels=["Young", "Mid", "Senior"])
    
    
    return df
