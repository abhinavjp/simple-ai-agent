"""
classify_email skill — makes a single structured LLM call to classify an email.
This is NOT a nested agent; it calls ChatOllama once with structured output.
"""
from pydantic import BaseModel
from typing import Literal
from langchain_core.tools import tool


class EmailClassification(BaseModel):
    """Structured output schema for email classification."""
    category: Literal["Timesheet", "Employee Import", "Employee Bulk Update", "Other"]
    confidence: float
    reasoning: str


@tool
def classify_email(email_text: str) -> dict:
    """Use this skill whenever you receive an email that needs to be classified. It analyzes the email content and returns its category as one of: Timesheet, Employee Import, Employee Bulk Update, or Other — along with confidence score and reasoning."""
    from agent.llm import get_llm

    llm = get_llm()
    structured_llm = llm.with_structured_output(EmailClassification)

    prompt = f"""Classify the following email into exactly one category:

- Timesheet: relates to time tracking, hours worked, timesheet submission or approval
- Employee Import: relates to importing new employee records in bulk from a file or system
- Employee Bulk Update: relates to updating existing employee records in bulk
- Other: does not fit any of the above categories

Email content:
{email_text}

Return the most appropriate category, your confidence (0.0 = not sure, 1.0 = certain), and a brief reasoning."""

    result = structured_llm.invoke(prompt)
    return {
        "category": result.category,
        "confidence": round(result.confidence, 2),
        "reasoning": result.reasoning,
    }
