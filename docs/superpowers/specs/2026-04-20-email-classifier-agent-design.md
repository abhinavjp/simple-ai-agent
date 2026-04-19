# Email Classifier Agent — Design Spec
**Date:** 2026-04-20  
**Status:** Approved

---

## Overview

A LangGraph ReAct agent that reads email content provided via a Streamlit UI, classifies it into one of four categories (Timesheet, Employee Import, Employee Bulk Update, Other), and streams its full reasoning trace back to the UI. The agent is backed by `gemma4:e4b` running locally via Ollama. Skills are self-contained folders discovered at runtime by a `SkillRegistry`.

---

## Goals

- Demonstrate a working ReAct loop (Thought → Action → Observation → Answer) visually
- Show Gemma 4's thinking mode alongside skill invocations
- Provide an extensible skill system modelled after Claude Code skills (folder + SKILL.md)
- Include a `skill_creator` meta-skill that generates new skill folders and registers them live
- Document code flow in plain structured English plus a LangGraph/LangChain jargon glossary

---

## Architecture

```
┌─────────────────────────────────────────────────────┐
│                  Streamlit UI                        │
│  [Email Text Area]  [Run Agent]  [Create Skill]      │
│  ─────────────────────────────────────────────────  │
│  Skills Panel       │  ReAct Trace                  │
│  • classify_email   │  Thought: ...                 │
│  • skill_creator    │  Action: classify_email(...)  │
│  • (dynamic)        │  Observation: {...}            │
│                     │  Final Answer: Timesheet       │
└─────────────────────────────────────────────────────┘
              │
              ▼
┌─────────────────────────────────────────────────────┐
│           LangGraph ReAct Agent                      │
│  create_react_agent(llm, registry.get_tools())       │
└─────────────────────────────────────────────────────┘
              │
       ┌──────┴──────┐
       ▼             ▼
┌───────────┐  ┌──────────────────────┐
│ ChatOllama│  │ SkillRegistry        │
│gemma4:e4b │  │ • classify_email     │
│think mode │  │ • skill_creator      │
│           │  │ • (auto-discovered)  │
└───────────┘  └──────────────────────┘
```

---

## Components

### 1. LLM Layer — `agent/llm.py`

- Provider: Ollama at `http://localhost:11434`
- Model: `gemma4:e4b`
- Parameters: `temperature=1.0`, `top_p=0.95`, `top_k=64`
- Thinking mode: enabled via `<|think|>` token in the system prompt

```python
ChatOllama(
    model="gemma4:e4b",
    base_url="http://localhost:11434",
    temperature=1.0,
    top_p=0.95,
    top_k=64,
)
```

### 2. ReAct Agent — `agent/agent.py`

Uses `langgraph.prebuilt.create_react_agent`. The agent receives:
- The LLM instance
- All tools from `SkillRegistry.get_tools()`
- A system prompt with `<|think|>` to surface Gemma 4's chain-of-thought

The agent runs the ReAct loop automatically:
1. **Thought** — model reasons internally (visible via `<think>` blocks in stream)
2. **Action** — model calls a skill with arguments
3. **Observation** — skill returns a result
4. **Final Answer** — model synthesises the conclusion

### 3. Skill Registry — `skills/registry.py`

At startup (and after `skill_creator` runs):
1. Scans `skills/*/SKILL.md`
2. Reads name + description from each `SKILL.md`
3. Dynamically imports the paired `.py` module and retrieves the `@tool` function
4. Registers it under the skill name

```python
class SkillRegistry:
    def load_all(self): ...        # scan and import skill folders
    def register(self, tool): ... # add a single skill
    def get_tools(self) -> list:  # return all tools for the agent
    def list_skills(self) -> list: # return metadata for the UI panel
```

### 4. Built-in Skills

#### `skills/classify_email/`
```
classify_email/
├── SKILL.md     # When to use: always when given an email to classify
└── classify.py  # @tool: accepts email_text str, returns {category, confidence, reasoning}
```

Categories returned: `Timesheet` | `Employee Import` | `Employee Bulk Update` | `Other`

The `classify_email` tool is a direct structured LLM call (not a nested agent loop) — it builds a classification prompt, calls `ChatOllama` once with a `StructuredOutputParser`, and returns a typed result. This avoids recursion while still using the LLM for semantic understanding.

#### `skills/skill_creator/`
```
skill_creator/
├── SKILL.md     # When to use: when user asks to create a new skill
└── creator.py   # @tool: accepts skill_name, description, logic_description
                 #        → writes skills/<name>/SKILL.md + <name>.py
                 #        → calls registry.reload()
```

`skill_creator` accesses the registry via a **module-level singleton** (`skills/registry.py` exposes a `REGISTRY` instance imported by both `app.py` and `creator.py`). After writing the new folder, it calls `REGISTRY.load_all()` so the new skill is live without a restart.

The generated skill folder follows the same structure so it is auto-discovered on the next registry scan.

### 5. SKILL.md Format

Every skill folder contains a `SKILL.md` with this structure:

```markdown
# skill-name

One-line description of what this skill does and WHEN the agent should invoke it.

## Parameters
- param_name: description and type

## Returns
Description of return value shape.
```

The description field is used verbatim as the LangChain `@tool` docstring, which is what the LLM reads to decide when to call the skill.

### 6. Streamlit UI — `app.py`

Layout:
- **Left sidebar:** Skills Panel — lists all registered skills with name + one-line description. Refreshes after `skill_creator` runs.
- **Main area:**
  - Text area for email content input
  - "Run Agent" button
  - ReAct trace expander — streams each step: Thought / Action / Observation / Final Answer
  - Final classification badge (colour-coded by category)

---

## Data Flow

```
User pastes email → clicks "Run Agent"
  → app.py calls agent.run(email_text)
    → agent invokes create_react_agent with registry.get_tools()
      → LLM thinks (Thought block streamed to UI)
      → LLM calls classify_email(email_text)
        → classify.py runs, returns {category, confidence, reasoning}
      → LLM receives Observation
      → LLM produces Final Answer
  → app.py renders trace + classification badge
```

---

## Project Structure

```
my-ai-agent/
├── app.py                          # Streamlit entry point
├── agent/
│   ├── __init__.py
│   ├── agent.py                    # LangGraph ReAct agent setup
│   └── llm.py                      # ChatOllama configuration
├── skills/
│   ├── registry.py                 # SkillRegistry — scans, imports, registers
│   ├── classify_email/
│   │   ├── SKILL.md
│   │   └── classify.py
│   └── skill_creator/
│       ├── SKILL.md
│       └── creator.py
├── docs/
│   ├── code_flow.md                # Structured English flow + jargon glossary
│   └── superpowers/specs/
│       └── 2026-04-20-email-classifier-agent-design.md
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Dependencies

```
langchain-ollama
langchain-core
langgraph
streamlit
```

---

## Git & GitHub

- Init: `git init` in project root
- Remote: `https://github.com/abhinavjp/simple-ai-agent.git`
- Initial commit includes all source + docs

---

## Deliverables

| Artifact | Description |
|---|---|
| `app.py` | Streamlit UI |
| `agent/` | LangGraph ReAct agent wired to Ollama |
| `skills/` | Registry + 2 built-in skills as folders |
| `docs/code_flow.md` | Structured English walkthrough + jargon glossary |
| `README.md` | Setup, usage, how it works |

---

## Out of Scope (v1)

- Persistent skill storage across restarts (skills folder acts as persistence)
- Authentication or email server integration
- Multiple email batch processing
- Unit tests
