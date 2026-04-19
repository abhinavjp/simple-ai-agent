# skill_creator

Use this skill when the user explicitly asks you to create a new skill. It generates a new skill folder containing SKILL.md and a Python implementation file, then immediately registers the new skill so it is available in the current session without a restart.

## Parameters
- skill_name: str - Name for the new skill (use snake_case, e.g. summarize_email)
- description: str - One sentence describing what the skill does and when to invoke it
- logic_description: str - Plain English description of what the skill's logic should do

## Returns
str — confirmation message with the created skill's name and folder path
