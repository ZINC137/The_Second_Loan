"""Simple judge-facing demo. Uses synthetic example values only."""

import streamlit as st

from backend.explanations.templates import explain
from backend.policies.risk_based import decide

st.set_page_config(page_title="The Second Loan", page_icon="₹", layout="centered")
st.title("The Second Loan")
st.caption("Synthetic demo only — this scaffold is not a validated lending model.")

with st.form("borrower"):
    case_id = st.text_input("Synthetic case ID", "demo-001")
    requested_amount = st.number_input("Requested amount (₹)", min_value=0, value=10000, step=500)
    tenure = st.number_input("Requested tenure (months)", min_value=1, value=6, step=1)
    previous_amount = st.number_input("Last closed loan amount (₹)", min_value=1, value=5000, step=500)
    previous_tenure = st.number_input("Last loan tenure (months)", min_value=1, value=3, step=1)
    income = st.number_input("Declared monthly income (₹)", min_value=0, value=22000, step=1000)
    max_days_late = st.number_input("Days late on last closed loan", min_value=0, value=0, step=1)
    submitted = st.form_submit_button("Show illustrative offer")

if submitted:
    result = decide({
        "case_id": case_id,
        "profile": {"declared_income": income},
        "request": {"amount": requested_amount, "tenure_months": tenure},
        "history": [{
            "amount": previous_amount,
            "tenure_months": previous_tenure,
            "disbursed_on": "2026-03-02",
            "max_days_late": max_days_late,
            "status": "closed",
        }],
    })
    st.metric("Illustrative offer", f"₹{result['offer_amount']:,.0f}")
    st.write(f"Tenure: {result['offer_tenure_months']} months")
    reasons = explain(result["reason_code"])
    st.write(reasons["reason_en"])
    st.write(reasons["reason_hi"])
