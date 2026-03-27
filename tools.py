"""
CreditSage Loan Advisory Tools
-------------------------------
Five @tool functions that the LLM agent can call to process loan applications.
All tools load applicant data from the CSV and return JSON strings.
"""

import json
import math
import os
import pandas as pd
from langchain_core.tools import tool

# ---------------------------------------------------------------------------
# Load CSV at module level (single read, shared across all tools)
# ---------------------------------------------------------------------------
CSV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "creditsage_loan_applications.csv")
df = pd.read_csv(CSV_PATH)
df.columns = df.columns.str.strip()  # Clean any whitespace in column names

# ---------------------------------------------------------------------------
# Hardcoded loan products catalogue — 4 products per loan category
# ---------------------------------------------------------------------------
LOAN_PRODUCTS = {
    "Personal": [
        {
            "name": "QuickCash Personal Loan",
            "provider": "CreditSage Finance",
            "min_amount": 50000,
            "max_amount": 500000,
            "interest_rate": 10.5,
            "max_tenure_months": 60,
            "processing_fee_pct": 1.5,
        },
        {
            "name": "FlexiPay Personal Loan",
            "provider": "CreditSage Finance",
            "min_amount": 100000,
            "max_amount": 1500000,
            "interest_rate": 12.0,
            "max_tenure_months": 48,
            "processing_fee_pct": 2.0,
        },
        {
            "name": "PrimeLine Personal Loan",
            "provider": "CreditSage Premium",
            "min_amount": 200000,
            "max_amount": 2000000,
            "interest_rate": 14.0,
            "max_tenure_months": 36,
            "processing_fee_pct": 1.0,
        },
        {
            "name": "ValueMax Personal Loan",
            "provider": "CreditSage Lite",
            "min_amount": 25000,
            "max_amount": 300000,
            "interest_rate": 16.0,
            "max_tenure_months": 24,
            "processing_fee_pct": 2.5,
        },
    ],
    "Home": [
        {
            "name": "DreamHome Loan",
            "provider": "CreditSage Housing",
            "min_amount": 500000,
            "max_amount": 10000000,
            "interest_rate": 8.5,
            "max_tenure_months": 360,
            "processing_fee_pct": 0.5,
        },
        {
            "name": "SmartHome Loan",
            "provider": "CreditSage Housing",
            "min_amount": 1000000,
            "max_amount": 7500000,
            "interest_rate": 9.0,
            "max_tenure_months": 300,
            "processing_fee_pct": 0.75,
        },
        {
            "name": "AffordHome Loan",
            "provider": "CreditSage Lite",
            "min_amount": 300000,
            "max_amount": 5000000,
            "interest_rate": 9.75,
            "max_tenure_months": 240,
            "processing_fee_pct": 1.0,
        },
        {
            "name": "PremiumHome Loan",
            "provider": "CreditSage Premium",
            "min_amount": 2500000,
            "max_amount": 100000000,
            "interest_rate": 10.5,
            "max_tenure_months": 360,
            "processing_fee_pct": 0.35,
        },
    ],
    "Vehicle": [
        {
            "name": "AutoEase Vehicle Loan",
            "provider": "CreditSage Auto",
            "min_amount": 100000,
            "max_amount": 2500000,
            "interest_rate": 9.0,
            "max_tenure_months": 84,
            "processing_fee_pct": 1.0,
        },
        {
            "name": "DriveNow Vehicle Loan",
            "provider": "CreditSage Auto",
            "min_amount": 200000,
            "max_amount": 1500000,
            "interest_rate": 10.5,
            "max_tenure_months": 60,
            "processing_fee_pct": 1.25,
        },
        {
            "name": "TwoWheeler Express Loan",
            "provider": "CreditSage Lite",
            "min_amount": 50000,
            "max_amount": 500000,
            "interest_rate": 11.5,
            "max_tenure_months": 48,
            "processing_fee_pct": 1.5,
        },
        {
            "name": "PremiumAuto Loan",
            "provider": "CreditSage Premium",
            "min_amount": 500000,
            "max_amount": 5000000,
            "interest_rate": 13.0,
            "max_tenure_months": 72,
            "processing_fee_pct": 0.75,
        },
    ],
    "Business": [
        {
            "name": "BizGrow Business Loan",
            "provider": "CreditSage Business",
            "min_amount": 200000,
            "max_amount": 5000000,
            "interest_rate": 12.0,
            "max_tenure_months": 60,
            "processing_fee_pct": 1.5,
        },
        {
            "name": "MSME Accelerator Loan",
            "provider": "CreditSage Business",
            "min_amount": 500000,
            "max_amount": 2500000,
            "interest_rate": 14.0,
            "max_tenure_months": 48,
            "processing_fee_pct": 2.0,
        },
        {
            "name": "QuickBiz Working Capital",
            "provider": "CreditSage Lite",
            "min_amount": 100000,
            "max_amount": 1000000,
            "interest_rate": 15.5,
            "max_tenure_months": 36,
            "processing_fee_pct": 2.5,
        },
        {
            "name": "Enterprise Growth Loan",
            "provider": "CreditSage Premium",
            "min_amount": 1000000,
            "max_amount": 50000000,
            "interest_rate": 18.0,
            "max_tenure_months": 60,
            "processing_fee_pct": 1.0,
        },
    ],
}

# Minimum monthly income required per loan type (INR)
# Rationale: Thresholds set based on typical EMI-to-income ratios needed to keep
# debt-to-income manageable for each loan category's principal range
INCOME_THRESHOLDS = {
    "Personal": 25000,   # ~₹25K covers EMIs up to ₹12.5K (50% DTI) for small principals
    "Vehicle": 30000,    # Vehicle + insurance/maintenance costs need higher income floor
    "Home": 50000,       # Home EMIs are large (₹7L+ principal, long tenure), need ₹50K+ income
    "Business": 40000,   # Business income is variable; higher floor provides default buffer
}

# Minimum credit score per loan type
# Rationale: Higher-risk loan categories (large principal, long tenure, variable income)
# require stronger credit history to protect against default
CREDIT_SCORE_THRESHOLDS = {
    "Personal": 650,     # Lower threshold — smaller amounts, shorter tenure, lower lender exposure
    "Vehicle": 650,      # Lower threshold — vehicle itself serves as collateral, reducing lender risk
    "Home": 700,         # Higher threshold — large principal (₹25L+), 15-30 year tenure exposure
    "Business": 700,     # Higher threshold — business income is variable and harder to verify
}

# Alias mapping for loan purpose normalization
PURPOSE_ALIASES = {
    "personal": "Personal",
    "home": "Home",
    "housing": "Home",
    "house": "Home",
    "vehicle": "Vehicle",
    "car": "Vehicle",
    "auto": "Vehicle",
    "bike": "Vehicle",
    "business": "Business",
    "msme": "Business",
    "commercial": "Business",
}


def _normalize_purpose(purpose: str) -> str:
    """Normalize loan purpose string to one of: Personal, Home, Vehicle, Business."""
    cleaned = purpose.strip().lower()
    return PURPOSE_ALIASES.get(cleaned, purpose.strip().title())


def _get_applicant(applicant_id: int) -> dict | None:
    """Fetch a single applicant row as a dict. Returns None if not found."""
    row = df[df["applicant_id"] == applicant_id]
    if row.empty:
        return None
    return row.iloc[0].to_dict()


# ===========================================================================
# Tool 1: get_applicant_summary
# ===========================================================================
@tool
def get_applicant_summary(applicant_id: int) -> str:
    """Retrieve and format all available data for a given applicant from the dataset.

    Returns demographics, financial profile, loan request details, and existing
    obligations in a readable format.

    Args:
        applicant_id: Unique identifier of the applicant (1-25).

    Returns:
        Formatted string with all applicant details, or an error message if not found.
    """
    try:
        applicant = _get_applicant(applicant_id)
        if applicant is None:
            return json.dumps({"error": f"Applicant ID {applicant_id} not found in dataset."})

        summary = {
            "applicant_id": int(applicant["applicant_id"]),
            "name": applicant["name"],
            "demographics": {
                "age": int(applicant["age"]),
                "gender": applicant["gender"],
                "city": applicant["city"],
            },
            "employment": {
                "type": applicant["employment_type"],
                "employer": applicant["employer_name"],
                "years_at_current_job": float(applicant["years_at_current_job"]),
            },
            "financial_profile": {
                "monthly_income_inr": float(applicant["monthly_income"]),
                "credit_score": int(applicant["credit_score"]),
                "existing_emi_inr": float(applicant["existing_emi"]),
            },
            "loan_request": {
                "purpose": applicant["loan_purpose"],
                "requested_amount_inr": float(applicant["requested_amount"]),
                "preferred_tenure_months": int(applicant["preferred_tenure_months"]),
                "down_payment_inr": float(applicant["down_payment"]),
                "collateral": applicant["collateral"],
            },
        }
        return json.dumps(summary, indent=2)

    except Exception as e:
        return json.dumps({"error": f"Failed to retrieve applicant summary: {str(e)}"})


# ===========================================================================
# Tool 2: check_eligibility
# ===========================================================================
@tool
def check_eligibility(applicant_id: int) -> str:
    """Check whether an applicant meets minimum loan eligibility criteria.

    Evaluates age (21-60), minimum income per loan type, credit score floor,
    and debt-to-income ratio (<50%).

    Args:
        applicant_id: Unique identifier of the applicant (1-25).

    Returns:
        JSON string with eligibility verdict: {eligible, reason, failed_criteria}.
    """
    try:
        applicant = _get_applicant(applicant_id)
        if applicant is None:
            return json.dumps({"error": f"Applicant ID {applicant_id} not found in dataset."})

        failed_criteria = []
        purpose = applicant["loan_purpose"]
        age = int(applicant["age"])
        income = float(applicant["monthly_income"])
        credit_score = int(applicant["credit_score"])
        existing_emi = float(applicant["existing_emi"])

        # Rule 1: Age must be between 21 and 60 (inclusive)
        if age < 21 or age > 60:
            failed_criteria.append(f"Age {age} is outside the eligible range of 21-60 years.")

        # Rule 2: Credit score must meet minimum for the loan type
        min_score = CREDIT_SCORE_THRESHOLDS.get(purpose, 650)
        if credit_score < min_score:
            failed_criteria.append(
                f"Credit score {credit_score} is below the minimum {min_score} required for {purpose} loans."
            )

        # Rule 3: Monthly income must meet minimum for the loan type
        min_income = INCOME_THRESHOLDS.get(purpose, 25000)
        if income < min_income:
            failed_criteria.append(
                f"Monthly income INR {income:,.0f} is below the minimum INR {min_income:,.0f} required for {purpose} loans."
            )

        # Rule 4: Debt-to-income ratio must be below 50%
        dti = (existing_emi / income) * 100 if income > 0 else 100
        if dti >= 50:
            failed_criteria.append(
                f"Debt-to-income ratio {dti:.1f}% exceeds the maximum allowed 50%."
            )

        eligible = len(failed_criteria) == 0
        reason = "Applicant meets all eligibility criteria." if eligible else "Applicant does NOT meet eligibility criteria."

        result = {
            "applicant_id": int(applicant["applicant_id"]),
            "name": applicant["name"],
            "eligible": eligible,
            "reason": reason,
            "failed_criteria": failed_criteria,
            "checks_performed": {
                "age": f"{age} (range: 21-60)",
                "credit_score": f"{credit_score} (min for {purpose}: {min_score})",
                "monthly_income": f"INR {income:,.0f} (min for {purpose}: INR {min_income:,.0f})",
                "dti_ratio": f"{dti:.1f}% (max: 50%)",
            },
        }
        return json.dumps(result, indent=2)

    except Exception as e:
        return json.dumps({"error": f"Eligibility check failed: {str(e)}"})


# ===========================================================================
# Tool 3: get_loan_products
# ===========================================================================
@tool
def get_loan_products(loan_purpose: str, requested_amount: float) -> str:
    """Find matching loan products based on loan purpose and requested amount.

    Returns up to 3 matching products with interest rates, tenure limits,
    and processing fees, sorted by lowest interest rate.

    Args:
        loan_purpose: Type of loan — Personal, Home, Vehicle, or Business.
        requested_amount: Loan amount requested in INR.

    Returns:
        JSON string with list of matching loan products.
    """
    try:
        purpose = _normalize_purpose(loan_purpose)
        products = LOAN_PRODUCTS.get(purpose)

        if products is None:
            return json.dumps({
                "error": f"Unknown loan purpose '{loan_purpose}'. Valid types: Personal, Home, Vehicle, Business."
            })

        # Filter products where requested_amount falls within [min_amount, max_amount]
        matching = [
            p for p in products
            if p["min_amount"] <= requested_amount <= p["max_amount"]
        ]

        # Sort by interest rate (lowest first) and take top 3
        matching.sort(key=lambda x: x["interest_rate"])
        top_products = matching[:3]

        if not top_products:
            return json.dumps({
                "loan_purpose": purpose,
                "requested_amount": requested_amount,
                "matching_products": [],
                "message": f"No {purpose} loan products available for INR {requested_amount:,.0f}. "
                           f"Available range: INR {min(p['min_amount'] for p in products):,.0f} - "
                           f"INR {max(p['max_amount'] for p in products):,.0f}.",
            })

        result = {
            "loan_purpose": purpose,
            "requested_amount": requested_amount,
            "matching_products": [
                {
                    "name": p["name"],
                    "provider": p["provider"],
                    "interest_rate_pct": p["interest_rate"],
                    "max_tenure_months": p["max_tenure_months"],
                    "processing_fee_pct": p["processing_fee_pct"],
                    "processing_fee_inr": round(requested_amount * p["processing_fee_pct"] / 100, 2),
                    "eligible_amount_range": f"INR {p['min_amount']:,.0f} - INR {p['max_amount']:,.0f}",
                }
                for p in top_products
            ],
        }
        return json.dumps(result, indent=2)

    except Exception as e:
        return json.dumps({"error": f"Product search failed: {str(e)}"})


# ===========================================================================
# Tool 4: calculate_emi
# ===========================================================================
@tool
def calculate_emi(principal: float, annual_rate: float, tenure_months: int) -> str:
    """Calculate monthly EMI using the standard reducing balance formula.

    Formula: EMI = P * r * (1+r)^n / ((1+r)^n - 1)
    where P = principal, r = monthly rate, n = tenure in months.

    Args:
        principal: Loan principal amount in INR.
        annual_rate: Annual interest rate as a percentage (e.g., 10.5 for 10.5%).
        tenure_months: Loan tenure in months.

    Returns:
        JSON string with EMI amount, total interest payable, and total amount payable.
    """
    try:
        if principal <= 0:
            return json.dumps({"error": "Principal must be greater than 0."})
        if tenure_months <= 0:
            return json.dumps({"error": "Tenure must be at least 1 month."})
        if annual_rate < 0:
            return json.dumps({"error": "Interest rate cannot be negative."})

        # Handle zero interest rate edge case
        if annual_rate == 0:
            emi = principal / tenure_months
            total_amount = principal
            total_interest = 0.0
        else:
            # Monthly interest rate (annual rate / 12 / 100)
            r = annual_rate / (12 * 100)
            n = tenure_months

            # Standard reducing balance EMI formula
            emi = principal * r * math.pow(1 + r, n) / (math.pow(1 + r, n) - 1)
            total_amount = emi * n
            total_interest = total_amount - principal

        result = {
            "principal_inr": round(principal, 2),
            "annual_interest_rate_pct": annual_rate,
            "tenure_months": tenure_months,
            "monthly_emi_inr": round(emi, 2),
            "total_interest_payable_inr": round(total_interest, 2),
            "total_amount_payable_inr": round(total_amount, 2),
        }
        return json.dumps(result, indent=2)

    except Exception as e:
        return json.dumps({"error": f"EMI calculation failed: {str(e)}"})


# ===========================================================================
# Tool 5: assess_risk_profile
# ===========================================================================
@tool
def assess_risk_profile(applicant_id: int) -> str:
    """Assess an applicant's risk tier (Low, Medium, High) based on multiple factors.

    Evaluates four dimensions: credit score, debt-to-income ratio,
    employment stability, and job tenure. Each is scored 1-3 (1=Low risk,
    3=High risk) and averaged to determine the overall risk tier.

    Args:
        applicant_id: Unique identifier of the applicant (1-25).

    Returns:
        JSON string with risk tier, individual dimension scores, and explanation.
    """
    try:
        applicant = _get_applicant(applicant_id)
        if applicant is None:
            return json.dumps({"error": f"Applicant ID {applicant_id} not found in dataset."})

        credit_score = int(applicant["credit_score"])
        income = float(applicant["monthly_income"])
        existing_emi = float(applicant["existing_emi"])
        employment_type = applicant["employment_type"]
        years_at_job = float(applicant["years_at_current_job"])

        scores = {}
        details = {}

        # Dimension 1: Credit Score Risk
        # >750 = excellent credit history → low risk
        # 650-750 = acceptable but some concerns → medium risk
        # <650 = poor credit history → high risk
        if credit_score > 750:
            scores["credit_score"] = 1
            details["credit_score"] = f"Score {credit_score} (>750) — Excellent credit history"
        elif credit_score >= 650:
            scores["credit_score"] = 2
            details["credit_score"] = f"Score {credit_score} (650-750) — Acceptable credit"
        else:
            scores["credit_score"] = 3
            details["credit_score"] = f"Score {credit_score} (<650) — Poor credit history"

        # Dimension 2: Debt-to-Income (DTI) Ratio
        # <20% = very manageable debt load → low risk
        # 20-40% = moderate debt obligations → medium risk
        # >40% = heavily leveraged → high risk
        dti = (existing_emi / income) * 100 if income > 0 else 100
        if dti < 20:
            scores["dti_ratio"] = 1
            details["dti_ratio"] = f"DTI {dti:.1f}% (<20%) — Low debt burden"
        elif dti <= 40:
            scores["dti_ratio"] = 2
            details["dti_ratio"] = f"DTI {dti:.1f}% (20-40%) — Moderate debt burden"
        else:
            scores["dti_ratio"] = 3
            details["dti_ratio"] = f"DTI {dti:.1f}% (>40%) — High debt burden"

        # Dimension 3: Employment Stability (combines employment type + years at job)
        # Salaried with solid tenure = most stable → low risk
        # Self-Employed / Business Owner with good tenure = moderate risk
        # Any type with very short tenure or new business = high risk
        if employment_type == "Salaried" and years_at_job >= 2:
            scores["employment_stability"] = 1
            details["employment_stability"] = f"{employment_type}, {years_at_job} yrs — Stable income with solid tenure"
        elif employment_type == "Salaried" and years_at_job < 2:
            scores["employment_stability"] = 2
            details["employment_stability"] = f"{employment_type}, {years_at_job} yrs — Stable type but short tenure"
        elif employment_type == "Self-Employed" and years_at_job >= 3:
            scores["employment_stability"] = 2
            details["employment_stability"] = f"{employment_type}, {years_at_job} yrs — Variable income, moderate stability"
        elif employment_type == "Business Owner" and years_at_job >= 5:
            scores["employment_stability"] = 2
            details["employment_stability"] = f"{employment_type}, {years_at_job} yrs — Established business"
        elif employment_type == "Business Owner" and years_at_job < 5:
            scores["employment_stability"] = 3
            details["employment_stability"] = f"{employment_type}, {years_at_job} yrs — New business, higher risk"
        else:
            scores["employment_stability"] = 3
            details["employment_stability"] = f"{employment_type}, {years_at_job} yrs — Short experience, higher risk"

        # Dimension 4: Loan-to-Income (LTI) Ratio
        # Measures how large the requested loan is relative to annual income.
        # LTI = requested_amount / (monthly_income * 12)
        # <3x annual income = comfortably serviceable → low risk
        # 3-5x annual income = stretching capacity → medium risk
        # >5x annual income = heavy burden relative to earnings → high risk
        requested_amount = float(applicant["requested_amount"])
        annual_income = income * 12
        lti = requested_amount / annual_income if annual_income > 0 else 999
        if lti < 3:
            scores["loan_to_income"] = 1
            details["loan_to_income"] = f"LTI {lti:.2f}x (<3x annual income) — Comfortably serviceable"
        elif lti <= 5:
            scores["loan_to_income"] = 2
            details["loan_to_income"] = f"LTI {lti:.2f}x (3-5x annual income) — Stretching capacity"
        else:
            scores["loan_to_income"] = 3
            details["loan_to_income"] = f"LTI {lti:.2f}x (>5x annual income) — Heavy burden"

        # Overall risk tier: average of all 4 dimension scores
        # <=1.5 → Low risk (strong across all dimensions)
        # <=2.25 → Medium risk (mixed signals)
        # >2.25 → High risk (multiple concerns)
        avg_score = sum(scores.values()) / len(scores)
        if avg_score <= 1.5:
            risk_tier = "Low"
        elif avg_score <= 2.25:
            risk_tier = "Medium"
        else:
            risk_tier = "High"

        result = {
            "applicant_id": int(applicant["applicant_id"]),
            "name": applicant["name"],
            "risk_tier": risk_tier,
            "average_risk_score": round(avg_score, 2),
            "dimension_scores": scores,
            "dimension_details": details,
            "scoring_guide": "Each dimension scored 1 (Low risk) to 3 (High risk). Overall: avg <=1.5=Low, <=2.25=Medium, >2.25=High.",
        }
        return json.dumps(result, indent=2)

    except Exception as e:
        return json.dumps({"error": f"Risk assessment failed: {str(e)}"})
