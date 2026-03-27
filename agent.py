"""
CreditSage Loan Advisory — Agent Module
========================================
Two-phase agentic pipeline:
  Phase 1 — Intent Router: LLM classifies the query into 4 intent categories.
  Phase 2 — Tool Agent: A LangGraph ReAct agent executes scoped tools for that intent.

The router is a separate, lightweight LLM call — it only outputs a classification
label. The agent then receives only the subset of tools relevant to the classified
intent, keeping responses focused and reducing hallucination risk.
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.prebuilt import create_react_agent

from tools import (
    check_eligibility,
    get_loan_products,
    calculate_emi,
    assess_risk_profile,
    get_applicant_summary,
)

load_dotenv()

# ---------------------------------------------------------------------------
# LLM Configuration
# ---------------------------------------------------------------------------

def _create_llm(temperature=0, max_tokens=2000):
    """Build a ChatOpenAI instance with the configured provider.

    We use gpt-4o-mini for the best cost-performance balance on advisory tasks.
    Temperature and max_tokens are tuned per call-site: the router uses temp=0
    for deterministic classification, while the advisory agent uses temp=0.1
    for slightly more natural phrasing.

    top_p is left at default 1.0 — OpenAI docs advise against setting both
    temperature and top_p simultaneously.
    """
    return ChatOpenAI(
        model="gpt-4o-mini",               # Best cost-quality for tool-calling tasks
        api_key=os.getenv("OPENAI_API_KEY"),
        temperature=temperature,
        max_tokens=max_tokens,
    )


# ---------------------------------------------------------------------------
# Step 1: Router — LLM-based intent classification
# ---------------------------------------------------------------------------

ROUTER_PROMPT = """You are a query classifier for CreditSage Financial Technologies — a loan advisory platform.

Classify the user query into EXACTLY ONE category. Output ONLY the label, nothing else.

ELIGIBILITY — Qualifying criteria, approval chances, what the applicant fails or passes,
  minimum requirements checks, credit score thresholds, risk tier assessment.

PRODUCT_MATCH — Available loan products, which bank/product to choose, interest rate comparisons,
  product recommendations based on the applicant's profile and loan purpose.

EMI_CALC — Monthly instalment calculations, total interest payable, what-if scenarios
  comparing different tenures or principal amounts, affordability analysis.

GENERAL — Everything else: greetings, applicant profile requests, document requirements,
  process explanations, general financial literacy questions.

If ambiguous, choose the PRIMARY intent. Default to GENERAL when unsure."""


def classify_intent(user_query: str, chat_history: list[dict] = None) -> str:
    """Use the LLM to classify user intent into one of 4 categories.

    This is a separate, lightweight LLM call that acts as the router.
    It does NOT use tools — it only returns a single category string.

    Args:
        user_query: The user's current message.
        chat_history: List of prior messages for context (optional).

    Returns:
        One of: "ELIGIBILITY", "PRODUCT_MATCH", "EMI_CALC", "GENERAL".
    """
    # temperature=0 for fully deterministic intent classification (no randomness needed)
    # max_tokens=20 because the router only outputs a single category label
    llm = _create_llm(temperature=0, max_tokens=20)

    messages = [SystemMessage(content=ROUTER_PROMPT)]

    # Include recent chat history for context (last 6 messages max to keep it fast)
    if chat_history:
        for msg in chat_history[-6:]:
            if msg["role"] == "user":
                messages.append(HumanMessage(content=msg["content"]))
            elif msg["role"] == "assistant":
                messages.append(AIMessage(content=msg["content"]))

    messages.append(HumanMessage(content=user_query))

    response = llm.invoke(messages)
    intent = response.content.strip().upper()

    # Validate — fall back to GENERAL if the LLM returns something unexpected
    valid_intents = {"ELIGIBILITY", "PRODUCT_MATCH", "EMI_CALC", "GENERAL"}
    if intent not in valid_intents:
        # Try to extract a valid intent from the response
        for valid in valid_intents:
            if valid in intent:
                return valid
        return "GENERAL"

    return intent


# ---------------------------------------------------------------------------
# Step 2: Tool-calling agent — executes tools based on classified intent
# ---------------------------------------------------------------------------

# Map each intent to the subset of tools the agent should have access to.
# This focuses the agent and prevents it from calling irrelevant tools.
INTENT_TOOL_MAP = {
    "ELIGIBILITY": [check_eligibility, assess_risk_profile, get_applicant_summary],
    "PRODUCT_MATCH": [get_loan_products, check_eligibility, get_applicant_summary],
    "EMI_CALC": [calculate_emi, get_applicant_summary],
    "GENERAL": [get_applicant_summary],
}

ADVISORY_PROMPT = """You are a senior loan advisor at CreditSage Financial Technologies, helping applicants
navigate their loan options with data-driven, personalised recommendations.

Context for this conversation:
- Applicant ID: {applicant_id}
- Query intent: {intent}

Core principles:
1. ALWAYS call tools before answering — never guess or fabricate financial figures.
2. Cite exact numbers from the dataset (income, credit score, EMI amounts).
3. Format all amounts in Indian Rupees using ₹ with commas (e.g., ₹5,50,000).
4. Keep explanations clear and actionable — explain *why*, not just *what*.
5. Fetch the applicant's data using get_applicant_summary if their profile is needed.

Per-intent behaviour:
- ELIGIBILITY → Run check_eligibility + assess_risk_profile. Walk through each criterion.
- PRODUCT_MATCH → Verify eligibility first, then call get_loan_products. Compare top options.
- EMI_CALC → Use calculate_emi. For comparison queries, call it multiple times and present a table.
- GENERAL → Pull applicant summary if relevant, otherwise answer from financial knowledge."""


def run_agent(user_query: str, applicant_id: int, chat_history: list[dict] = None) -> dict:
    """Main entry point — classifies intent and runs the appropriate tool-calling agent.

    Args:
        user_query: The user's current message.
        applicant_id: Currently selected applicant ID.
        chat_history: List of prior messages [{"role": "user"|"assistant", "content": str}].

    Returns:
        Dict with keys: "intent" (str) and "response" (str).
    """
    if chat_history is None:
        chat_history = []

    # Step 1: Classify intent using the router
    intent = classify_intent(user_query, chat_history)

    # Step 2: Select tools for this intent
    tools = INTENT_TOOL_MAP.get(intent, [get_applicant_summary])

    # Step 3: Build the react agent using langgraph
    # temperature=0.1 for mostly deterministic but slightly natural-sounding advisory responses
    # max_tokens=2000 to allow detailed explanations with comparison tables when needed
    llm = _create_llm(temperature=0.1, max_tokens=2000)

    system_prompt = ADVISORY_PROMPT.format(applicant_id=applicant_id, intent=intent)

    agent = create_react_agent(
        model=llm,
        tools=tools,
        prompt=system_prompt,
    )

    # Build message list with chat history for session memory
    messages = []
    for msg in chat_history[-10:]:  # Last 10 messages for context window efficiency
        if msg["role"] == "user":
            messages.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            messages.append(AIMessage(content=msg["content"]))
    messages.append(HumanMessage(content=user_query))

    # Step 4: Execute the agent
    result = agent.invoke({"messages": messages})

    # Extract the final AI response from the result
    response_text = ""
    for msg in reversed(result["messages"]):
        if isinstance(msg, AIMessage) and msg.content and not msg.tool_calls:
            response_text = msg.content
            break

    return {
        "intent": intent,
        "response": response_text or "I apologize, I couldn't generate a response. Please try rephrasing your question.",
    }
