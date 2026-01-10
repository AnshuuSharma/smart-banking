import os
import time
import joblib
import pandas as pd
from flask import Flask, jsonify, render_template
from sqlalchemy import create_engine, Column, String, Integer, Float, Numeric
from sqlalchemy.orm import declarative_base, sessionmaker
from sqlalchemy.exc import OperationalError
from dotenv import load_dotenv
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), "../src"))
from src.credit_risk_feature_engg import feature_engineering 
from flask_cors import CORS

# dotenv_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), '.env')


# -------------------------------------------------
# Load environment variables
# -------------------------------------------------
load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    raise ValueError("DATABASE_URL not found in environment variables")

# -------------------------------------------------
# Database setup
# -------------------------------------------------
engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
    pool_size=5,
    max_overflow=10
)

SessionLocal = sessionmaker(bind=engine)
Base = declarative_base()

# -------------------------------------------------
# Models
# -------------------------------------------------
class CustomerLTV(Base):
    __tablename__ = "customer_lifetime_value_raw"

    customer_id = Column(String(15), primary_key=True)
    age = Column(Integer)
    total_transactions = Column(Integer)
    avg_transaction_value = Column(Numeric(12, 2))
    max_transaction_value = Column(Numeric(12, 2))
    min_transaction_value = Column(Numeric(12, 2))
    total_spent = Column(Numeric(12, 2))
    active_days = Column(Integer)
    last_transaction_days_ago = Column(Integer)
    loyalty_points_earned = Column(Integer)
    referral_count = Column(Integer)
    cashback_received = Column(Numeric(12, 2))
    app_usage_frequency = Column(String(10))
    preferred_payment_method = Column(String(20))
    support_tickets_raised = Column(Integer)
    issue_resolution_time = Column(Numeric(6, 2))
    customer_satisfaction_score = Column(Integer)


class CreditRisk(Base):
    __tablename__ = "credit_risk_raw"

    customer_id = Column(String(20), primary_key=True)
    person_income = Column(Integer)
    person_home_ownership = Column(String(20))
    person_emp_length = Column(Float)
    loan_intent = Column(String(50))
    loan_grade = Column(String(10))
    loan_amnt = Column(Integer)
    loan_int_rate = Column(Float)
    loan_percent_income = Column(Float)
    cb_person_default_on_file = Column(String(10))
    cb_person_cred_hist_length = Column(Integer)

# -------------------------------------------------
# Create tables safely
# -------------------------------------------------
print("⏳ Connecting to database...")
for i in range(10):
    try:
        Base.metadata.create_all(engine)
        print("✅ Database connected and tables ready")
        break
    except OperationalError:
        print(f"Retrying DB connection ({i+1}/10)...")
        time.sleep(3)

# -------------------------------------------------
# Load ML models
# -------------------------------------------------
clv_model = joblib.load("models/linear_regression_pipeline.pkl")
credit_risk_model = joblib.load("models/credit_risk_xgb_model.pkl")

# -------------------------------------------------
# Flask App
# -------------------------------------------------
app = Flask(__name__)
CORS(app)
# -------------------------------------------------
# Helper: convert SQLAlchemy objects to DataFrame
# -------------------------------------------------
def credit_risk_to_df(cr: CreditRisk, customer: CustomerLTV) -> pd.DataFrame:
    data = {
        "person_age": customer.age,
        "person_income": cr.person_income,
        "person_home_ownership": cr.person_home_ownership,
        "person_emp_length": cr.person_emp_length,
        "loan_intent": cr.loan_intent,
        "loan_grade": cr.loan_grade,
        "loan_amnt": cr.loan_amnt,
        "loan_int_rate": cr.loan_int_rate,
        "loan_percent_income": cr.loan_percent_income,
        "cb_person_default_on_file": cr.cb_person_default_on_file,
        "cb_person_cred_hist_length": cr.cb_person_cred_hist_length
    }
    return pd.DataFrame([data])

# -------------------------------------------------
# Routes
# -------------------------------------------------
@app.route("/")
def home():
    return render_template("app/templates/index.html")

@app.route("/predict/<string:customer_id>", methods=["GET"])
def predict(customer_id):
    db = SessionLocal()
    try:
        customer = db.query(CustomerLTV).filter_by(customer_id=customer_id).first()
        credit = db.query(CreditRisk).filter_by(customer_id=customer_id).first()

        if not customer or not credit:
            return jsonify({"error": "Customer not found"}), 404

        # ---- Prepare credit risk features ----
        cr_df = credit_risk_to_df(credit, customer)
        cr_features = feature_engineering(cr_df)  # Apply same preprocessing as training

        # ---- Credit risk prediction ----
        credit_risk_prob = credit_risk_model.predict_proba(cr_features)[:, 1][0]
        credit_risk_percent = round(credit_risk_prob * 100, 2)

        # ---- LTV prediction ----
        clv_features = pd.DataFrame([{
            "Age": customer.age,
            "Total_Transactions": customer.total_transactions,
            "Avg_Transaction_Value": float(customer.avg_transaction_value),
            "Max_Transaction_Value": float(customer.max_transaction_value),
            "Min_Transaction_Value": float(customer.min_transaction_value),
            "Total_Spent": float(customer.total_spent),
            "Active_Days": customer.active_days,
            "Last_Transaction_Days_Ago": customer.last_transaction_days_ago,
            "Loyalty_Points_Earned": customer.loyalty_points_earned,
            "Referral_Count": customer.referral_count,
            "Cashback_Received": float(customer.cashback_received),
            "App_Usage_Frequency": customer.app_usage_frequency,
            "Preferred_Payment_Method": customer.preferred_payment_method,
            "Support_Tickets_Raised": customer.support_tickets_raised,
            "Issue_Resolution_Time": float(customer.issue_resolution_time),
            "Customer_Satisfaction_Score": customer.customer_satisfaction_score
        }])
        ltv = float(clv_model.predict(clv_features)[0])

        return jsonify({
             "customer_id": str(customer_id),
             "credit_risk_percent": round(float(credit_risk_prob * 100), 2),
             "ltv": round(float(ltv), 2)
        })

    finally:
        db.close()

# -------------------------------------------------
# Run server
# -------------------------------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
