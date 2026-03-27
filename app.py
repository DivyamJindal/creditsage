"""
CreditSage Loan Advisory — Streamlit Interface
================================================
Conversational UI for loan applicants to interact with the CreditSage
AI advisor. Features applicant selection, chat history, and session memory.
"""

import streamlit as st
import pandas as pd
import os
from agent import run_agent

# Page setup
st.set_page_config(
    page_title="CreditSage — Loan Advisory",
    page_icon="💰",
    layout="wide",
)

# Load applicant data
@st.cache_data
def load_data():
    return pd.read_csv("creditsage_loan_applications.csv")

df = load_data()

# Session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "applicant_id" not in st.session_state:
    st.session_state.applicant_id = int(df["applicant_id"].iloc[0])

# ---------------------------------------------------------------------------
# Sidebar — applicant selection + snapshot
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("💰 CreditSage")
    st.caption("AI Loan Advisory Agent")
    st.divider()

    # Applicant selector
    st.subheader("Select Applicant")
    options = {row["applicant_id"]: f"{int(row['applicant_id']):02d} — {row['name']}" for _, row in df.iterrows()}
    selected = st.selectbox("Applicant", list(options.keys()), format_func=lambda x: options[x], label_visibility="collapsed")

    if selected != st.session_state.applicant_id:
        st.session_state.applicant_id = selected
        st.session_state.messages = []
        st.rerun()

    st.divider()

    # Applicant Snapshot
    r = df[df["applicant_id"] == st.session_state.applicant_id].iloc[0]

    with st.expander("📋 Applicant Snapshot", expanded=True):
        st.markdown(f"**{r['name']}** (ID: {int(r['applicant_id'])})")
        st.markdown(f"{int(r['age'])} yrs · {r['gender']} · {r['city']}")
        st.divider()

        c1, c2 = st.columns(2)
        c1.metric("Monthly Income", f"₹{r['monthly_income']:,.0f}")
        c2.metric("Credit Score", int(r["credit_score"]))

        c3, c4 = st.columns(2)
        c3.metric("Loan Purpose", r["loan_purpose"])
        c4.metric("Amount", f"₹{r['requested_amount']:,.0f}")

        st.caption(f"Employment: {r['employment_type']} at {r['employer_name']}")
        st.caption(f"Tenure: {int(r['preferred_tenure_months'])} months · Existing EMI: ₹{r['existing_emi']:,.0f}")
        st.caption(f"Down Payment: ₹{r['down_payment']:,.0f} · Collateral: {r['collateral']}")

    st.divider()

    # Clear conversation
    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    # Suggested queries
    with st.expander("💡 Try asking"):
        st.markdown("""
- "Is this applicant eligible?"
- "What loan products are available?"
- "Calculate EMI for 5 years at 10.5%"
- "Compare 3-year vs 5-year tenure"
- "What is their risk profile?"
- "Show the applicant's details"
""")

# ---------------------------------------------------------------------------
# Main chat area
# ---------------------------------------------------------------------------
st.title("💰 CreditSage Loan Advisory")
st.caption(f"Reviewing: **{r['name']}** · {r['loan_purpose']} Loan · ₹{r['requested_amount']:,.0f}")

# Empty state
if not st.session_state.messages:
    st.info("Ask about loan eligibility, compare products, calculate EMIs, or review the applicant's risk profile.")

# Chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant" and "intent" in msg:
            badges = {
                "ELIGIBILITY": "✅ Eligibility",
                "PRODUCT_MATCH": "🏦 Product Match",
                "EMI_CALC": "🧮 EMI Calculation",
                "GENERAL": "💬 General",
            }
            st.caption(f"Routed: {badges.get(msg['intent'], msg['intent'])}")
        st.markdown(msg["content"])

# Chat input
if user_input := st.chat_input("Ask about this applicant's loan options..."):
    with st.chat_message("user"):
        st.markdown(user_input)
    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.chat_message("assistant"):
        with st.spinner("Analysing..."):
            try:
                result = run_agent(
                    user_query=user_input,
                    applicant_id=st.session_state.applicant_id,
                    chat_history=st.session_state.messages[:-1],
                )
                intent = result["intent"]
                response = result["response"]

                badges = {
                    "ELIGIBILITY": "✅ Eligibility",
                    "PRODUCT_MATCH": "🏦 Product Match",
                    "EMI_CALC": "🧮 EMI Calculation",
                    "GENERAL": "💬 General",
                }
                st.caption(f"Routed: {badges.get(intent, intent)}")
                st.markdown(response)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response,
                    "intent": intent,
                })
            except Exception as e:
                err = f"Error: {str(e)}"
                st.error(err)
                st.session_state.messages.append({"role": "assistant", "content": err, "intent": "ERROR"})
