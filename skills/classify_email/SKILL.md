# classify_email

Use this skill whenever you receive an email that needs to be classified. It analyzes the email content and returns its category as one of: Timesheet, Employee Import, Employee Bulk Update, or Other — along with confidence score and reasoning.

## Parameters
- email_text: str - The full text content of the email to classify

## Returns
dict with keys: category (str), confidence (float 0.0–1.0), reasoning (str)
