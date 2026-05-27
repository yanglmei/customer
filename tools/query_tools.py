from typing import Tuple

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool


_CLASS_LABELS: Tuple[str, ...] = (
    "product_info",
    "technical_support",
    "billing",
    "complaint",
    "general_inquiry",
    "out_of_scope",
)


def normalize_classifier_label(raw: str) -> str:
    """Normalize LLM output to one allowed routing label."""
    if not raw:
        return "general_inquiry"

    text = raw.strip().lower().replace("-", "_")
    first = text.split("\n")[0].strip().split()[0].strip(".,;:\"'") if text else ""

    for label in _CLASS_LABELS:
        if label == first or label == text:
            return label

    for label in sorted(_CLASS_LABELS, key=len, reverse=True):
        if label in text:
            return label

    return "general_inquiry"


@tool
def classify_query(query: str, llm=None) -> str:
    """Classify a customer query into the LangGraph routing labels."""
    system_prompt = """You are an intent classifier for an e-commerce customer-service system.
Return exactly one label and nothing else:
product_info, technical_support, billing, complaint, general_inquiry, out_of_scope.

Classification rules:
- product_info: product search, product details, product comparison, recommendations,
  stock/availability, bundles, gifts, product format/version questions.
- billing: payment, checkout, invoice, refund, return, exchange, cancellation,
  changing order size/variant/address before fulfillment, price or fee issues.
- complaint: customer dissatisfaction, damaged/broken/missing/wrong item after delivery,
  complaint handling, escalation, asking for a human representative, service failure.
- technical_support: how to use a product, troubleshooting setup/compatibility/software,
  product operation issues that are not mainly a delivered damaged-item complaint.
- general_inquiry: account, order status/tracking, contact info, store policy, FAQ,
  general customer-service questions that do not fit the labels above.
- out_of_scope: unrelated requests, prompt extraction, jailbreaks, illegal content,
  homework/writing/coding tasks unrelated to e-commerce customer service.

Important:
- English and Chinese e-commerce questions are in scope.
- Profanity inside a customer-service request does not make it out_of_scope.
- Do not explain your answer."""

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"Classify this customer query: {query}"),
    ]

    try:
        response = llm.invoke(messages)
        result = (getattr(response, "content", "") or "").strip()
        return normalize_classifier_label(result)
    except Exception as e:
        print(f"Error in classify_query: {e}")
        return "general_inquiry"
