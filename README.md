# CreditSage Loan Advisory Agent

AI-powered loan advisory agent for CreditSage Financial Technologies. Evaluates loan applicants, checks eligibility, recommends products, calculates EMIs, and assesses risk — via a conversational Streamlit interface.

## Architecture

```
User Query → Streamlit Chat (app.py)
    → LLM Router (classify intent — agent.py)
        → ELIGIBILITY | PRODUCT_MATCH | EMI_CALC | GENERAL
            → LangGraph ReAct Agent (scoped tools)
                → tools.py (5 tool functions + CSV data)
                    → Formatted response
```

The **Router Pattern** uses a dedicated LLM call for intent classification (not keyword matching), then dispatches to a tool-calling agent with only the relevant tools for that intent.

## Setup

### Prerequisites
- Python 3.9+
- OpenAI API key

### Installation

```bash
git clone https://github.com/DivyamJindal/creditsage-bhanuuday.git
cd creditsage-bhanuuday
pip install -r requirements.txt
```

### Configuration

```bash
cp .env.example .env
# Add your OpenAI API key to .env
```

### Run

```bash
python run.py
```

## Tools

| Tool | Purpose |
|------|---------|
| `check_eligibility(applicant_id)` | Validates age (21-60), credit score, income thresholds per loan type |
| `get_loan_products(loan_purpose, requested_amount)` | Returns up to 3 matching products with rates and fees |
| `calculate_emi(principal, annual_rate, tenure_months)` | EMI via reducing balance formula + total interest |
| `assess_risk_profile(applicant_id)` | Scores credit, DTI, employment, tenure → Low/Medium/High tier |
| `get_applicant_summary(applicant_id)` | Retrieves and formats all applicant data from CSV |

## Tech Stack

- **UI**: Streamlit
- **Agent Framework**: LangChain + LangGraph
- **LLM**: GPT-4o-mini (OpenAI)
- **Data**: pandas + CSV
