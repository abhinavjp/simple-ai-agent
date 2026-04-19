# Email Classifier Agent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a LangGraph ReAct agent that classifies emails into four categories via a Streamlit UI, showing full reasoning traces and supporting live-extensible skills.

**Architecture:** A `SkillRegistry` singleton scans `skills/*/SKILL.md` at startup and dynamically imports each skill as a LangChain `@tool`. A `create_react_agent` from LangGraph is wired to `gemma4:e4b` via `ChatOllama` with thinking mode enabled, and Streamlit streams every ReAct step (Thought / Action / Observation / Final Answer) to the UI.

**Tech Stack:** Python 3.11+, LangGraph, LangChain-Ollama, Streamlit, Pydantic v2, Ollama (local, default port 11434)

---

## File Map

| File | Responsibility |
|---|---|
| `requirements.txt` | Pinned dependencies |
| `.gitignore` | Python + Streamlit ignores |
| `agent/__init__.py` | Package marker |
| `agent/llm.py` | Returns a configured `ChatOllama` instance |
| `agent/agent.py` | Builds and returns the LangGraph ReAct agent |
| `skills/registry.py` | `SkillRegistry` class + module-level `REGISTRY` singleton |
| `skills/classify_email/SKILL.md` | Skill description (read by registry, used as tool docstring) |
| `skills/classify_email/classify.py` | `@tool` — direct structured LLM call, returns `{category, confidence, reasoning}` |
| `skills/skill_creator/SKILL.md` | Meta-skill description |
| `skills/skill_creator/creator.py` | `@tool` — writes new skill folder, calls `REGISTRY.load_all()` |
| `app.py` | Streamlit UI — sidebar skills panel, email input, ReAct trace, badge |
| `docs/code_flow.md` | Structured English walkthrough + LangGraph/LangChain jargon glossary |
| `README.md` | Setup, prerequisites, run instructions |

---

## Task 1: Project Scaffold + Git Init

**Files:**
- Create: `requirements.txt`
- Create: `.gitignore`
- Create: `agent/__init__.py`
- Create: `skills/__init__.py` (empty)

- [ ] **Step 1: Create `requirements.txt`**

```
langchain-ollama>=0.2.0
langchain-core>=0.3.0
langgraph>=0.2.0
streamlit>=1.32.0
pydantic>=2.0.0
```

- [ ] **Step 2: Create `.gitignore`**

```
__pycache__/
*.pyc
*.pyo
.env
venv/
.venv/
*.egg-info/
dist/
build/
.streamlit/
```

- [ ] **Step 3: Create empty package markers**

`agent/__init__.py` — empty file.  
`skills/__init__.py` — empty file.

- [ ] **Step 4: Install dependencies**

Run: `pip install -r requirements.txt`

Expected: all packages install without error.

- [ ] **Step 5: Git init and set remote**

```bash
cd D:/Projects/my-ai-agent
git init
git remote add origin https://github.com/abhinavjp/simple-ai-agent.git
```

Expected: `.git/` folder created, remote named `origin` set.

- [ ] **Step 6: Initial commit of scaffold**

```bash
git add requirements.txt .gitignore agent/__init__.py skills/__init__.py
git commit -m "chore: project scaffold"
```

---

## Task 2: LLM Layer

**Files:**
- Create: `agent/llm.py`

- [ ] **Step 1: Create `agent/llm.py`**

```python
"""Provides a configured ChatOllama instance for gemma4:e4b."""
from langchain_ollama import ChatOllama


def get_llm() -> ChatOllama:
    """Return a ChatOllama instance pointing at the local Ollama server."""
    return ChatOllama(
        model="gemma4:e4b",
        base_url="http://localhost:11434",
        temperature=1.0,
        top_p=0.95,
        top_k=64,
    )
```

- [ ] **Step 2: Smoke-test the LLM connection**

Open a Python REPL in the project root:

```python
from agent.llm import get_llm
llm = get_llm()
print(llm.invoke("Say hello in one word.").content)
```

Expected: Ollama responds with a single word. If you get a connection error, make sure Ollama is running (`ollama serve`) and `gemma4:e4b` is pulled (`ollama pull gemma4:e4b`).

- [ ] **Step 3: Commit**

```bash
git add agent/llm.py
git commit -m "feat: LLM layer — ChatOllama gemma4:e4b"
```

---

## Task 3: Skill Registry

**Files:**
- Create: `skills/registry.py`

- [ ] **Step 1: Create `skills/registry.py`**

```python
"""
SkillRegistry — scans skills/*/SKILL.md at startup, dynamically imports
each skill's @tool function, and exposes them to the LangGraph agent.
"""
import importlib.util
import sys
from pathlib import Path

from langchain_core.tools import BaseTool

# Absolute path to the skills/ directory
SKILLS_DIR = Path(__file__).parent


class SkillRegistry:
    """Discovers and holds all available skills as LangChain tools."""

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}

    def load_all(self) -> None:
        """Scan skills/*/SKILL.md, import each skill module, register @tool instances."""
        self._tools.clear()
        for skill_md in sorted(SKILLS_DIR.glob("*/SKILL.md")):
            skill_dir = skill_md.parent
            skill_name = skill_dir.name

            # Find the first .py file in the skill folder
            py_files = [
                f for f in skill_dir.glob("*.py") if f.name != "__init__.py"
            ]
            if not py_files:
                continue

            py_file = py_files[0]
            module_key = f"skill_{skill_name}"

            # Dynamic import — each skill gets its own module entry
            spec = importlib.util.spec_from_file_location(module_key, py_file)
            if spec is None or spec.loader is None:
                continue
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_key] = module
            spec.loader.exec_module(module)

            # Find the BaseTool instance (@tool produces a StructuredTool subclass)
            for attr_name in dir(module):
                attr = getattr(module, attr_name)
                if isinstance(attr, BaseTool):
                    self._tools[skill_name] = attr
                    break

    def register(self, tool: BaseTool) -> None:
        """Manually register a tool (used by skill_creator after writing files)."""
        self._tools[tool.name] = tool

    def get_tools(self) -> list[BaseTool]:
        """Return all registered tools for use by the agent."""
        return list(self._tools.values())

    def list_skills(self) -> list[dict]:
        """Return skill metadata for the Streamlit sidebar."""
        return [
            {"name": name, "description": tool.description}
            for name, tool in self._tools.items()
        ]


# Module-level singleton — imported by app.py, agent.py, and skill_creator
REGISTRY = SkillRegistry()
```

Note: `REGISTRY.load_all()` is NOT called here because the skill folders don't exist yet. It will be called in `app.py` after all skill modules are on disk.

- [ ] **Step 2: Verify registry scans (smoke test)**

```python
from skills.registry import REGISTRY
REGISTRY.load_all()
print(REGISTRY.list_skills())  # [] — no skills yet, that's expected
```

Expected: `[]` with no errors.

- [ ] **Step 3: Commit**

```bash
git add skills/registry.py
git commit -m "feat: SkillRegistry — auto-discover and load skill folders"
```

---

## Task 4: classify_email Skill

**Files:**
- Create: `skills/classify_email/SKILL.md`
- Create: `skills/classify_email/classify.py`

- [ ] **Step 1: Create `skills/classify_email/SKILL.md`**

```markdown
# classify_email

Use this skill whenever you receive an email that needs to be classified. It analyzes the email content and returns its category as one of: Timesheet, Employee Import, Employee Bulk Update, or Other — along with confidence score and reasoning.

## Parameters
- email_text: str - The full text content of the email to classify

## Returns
dict with keys: category (str), confidence (float 0.0–1.0), reasoning (str)
```

- [ ] **Step 2: Create `skills/classify_email/classify.py`**

```python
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
```

- [ ] **Step 3: Verify skill is discovered by registry**

```python
from skills.registry import REGISTRY
REGISTRY.load_all()
skills = REGISTRY.list_skills()
print(skills)
# Expected: [{'name': 'classify_email', 'description': 'Use this skill whenever...'}]
```

- [ ] **Step 4: Smoke-test the skill directly**

```python
from skills.registry import REGISTRY
REGISTRY.load_all()
tools = REGISTRY.get_tools()
classify = tools[0]
result = classify.invoke({"email_text": "Hi, please find my timesheet for week 15 attached."})
print(result)
# Expected: {'category': 'Timesheet', 'confidence': 0.95, 'reasoning': '...'}
```

- [ ] **Step 5: Commit**

```bash
git add skills/classify_email/
git commit -m "feat: classify_email skill — structured LLM classification"
```

---

## Task 5: skill_creator Skill

**Files:**
- Create: `skills/skill_creator/SKILL.md`
- Create: `skills/skill_creator/creator.py`

- [ ] **Step 1: Create `skills/skill_creator/SKILL.md`**

```markdown
# skill_creator

Use this skill when the user explicitly asks you to create a new skill. It generates a new skill folder containing SKILL.md and a Python implementation file, then immediately registers the new skill so it is available in the current session without a restart.

## Parameters
- skill_name: str - Name for the new skill (use snake_case, e.g. summarize_email)
- description: str - One sentence describing what the skill does and when to invoke it
- logic_description: str - Plain English description of what the skill's logic should do

## Returns
str — confirmation message with the created skill's name and folder path
```

- [ ] **Step 2: Create `skills/skill_creator/creator.py`**

```python
"""
skill_creator meta-skill — generates a new skill folder at runtime.
Writes SKILL.md + a .py stub, then reloads the REGISTRY so the new skill
is immediately available to the agent without a process restart.
"""
from pathlib import Path
from langchain_core.tools import tool

# skills/ directory is two levels up from this file
SKILLS_DIR = Path(__file__).parent.parent


@tool
def skill_creator(skill_name: str, description: str, logic_description: str) -> str:
    """Use this skill when the user explicitly asks you to create a new skill. It generates a new skill folder containing SKILL.md and a Python implementation file, then immediately registers the new skill so it is available in the current session without a restart."""
    # Normalise name to snake_case
    safe_name = (
        skill_name.lower()
        .replace(" ", "_")
        .replace("-", "_")
    )

    skill_dir = SKILLS_DIR / safe_name
    skill_dir.mkdir(parents=True, exist_ok=True)

    # Write SKILL.md
    skill_md_content = f"""# {safe_name}

{description}

## Parameters
- input: str - The input to process

## Returns
dict with a result key containing the output string.
"""
    (skill_dir / "SKILL.md").write_text(skill_md_content, encoding="utf-8")

    # Write Python stub
    py_content = f'''"""
{safe_name} skill — auto-generated by skill_creator.
Replace the body of {safe_name}() with your real logic.
"""
from langchain_core.tools import tool


@tool
def {safe_name}(input: str) -> dict:
    """{description}"""
    # Logic: {logic_description}
    return {{"result": f"Skill \\'{safe_name}\\' received: {{input}}"}}
'''
    (skill_dir / f"{safe_name}.py").write_text(py_content, encoding="utf-8")

    # Reload the module-level singleton so the new skill is live immediately
    from skills.registry import REGISTRY
    REGISTRY.load_all()

    return f"Skill '{safe_name}' created at skills/{safe_name}/ and registered successfully."
```

- [ ] **Step 3: Verify both skills are discovered**

```python
from skills.registry import REGISTRY
REGISTRY.load_all()
for s in REGISTRY.list_skills():
    print(s["name"], "—", s["description"][:60])
# Expected: two lines — classify_email and skill_creator
```

- [ ] **Step 4: Smoke-test skill_creator**

```python
from skills.registry import REGISTRY
REGISTRY.load_all()
tools = {t.name: t for t in REGISTRY.get_tools()}
result = tools["skill_creator"].invoke({
    "skill_name": "test_skill",
    "description": "A test skill that echoes input.",
    "logic_description": "Return the input unchanged."
})
print(result)
# Expected: "Skill 'test_skill' created at skills/test_skill/ and registered successfully."

# Verify it's now in the registry
print([s["name"] for s in REGISTRY.list_skills()])
# Expected: ['classify_email', 'skill_creator', 'test_skill']
```

Then delete the test skill folder before committing:

```bash
rm -rf skills/test_skill/
```

- [ ] **Step 5: Commit**

```bash
git add skills/skill_creator/
git commit -m "feat: skill_creator meta-skill — generate and register skills at runtime"
```

---

## Task 6: ReAct Agent

**Files:**
- Create: `agent/agent.py`

- [ ] **Step 1: Create `agent/agent.py`**

```python
"""
Builds the LangGraph ReAct agent.

create_react_agent wires the LLM to the skill registry tools and runs
the Thought → Action → Observation → Answer loop automatically.
The <|think|> token in the system prompt activates Gemma 4's internal
chain-of-thought, which surfaces as <think>...</think> blocks in the stream.
"""
from langchain_core.messages import SystemMessage
from langgraph.prebuilt import create_react_agent

from agent.llm import get_llm
from skills.registry import SkillRegistry

SYSTEM_PROMPT = """\
<|think|>
You are an email classification agent with access to a set of skills.

When the user gives you an email, ALWAYS invoke the classify_email skill to \
classify it into one of: Timesheet, Employee Import, Employee Bulk Update, or Other.

If the user asks you to create a new skill, invoke the skill_creator skill.

After receiving the skill result, give a short final answer stating the classification \
and the reasoning. Do not repeat the full email content.
"""


def build_agent(registry: SkillRegistry):
    """Return a compiled LangGraph ReAct agent loaded with all registered skills."""
    llm = get_llm()
    tools = registry.get_tools()
    return create_react_agent(
        model=llm,
        tools=tools,
        prompt=SystemMessage(content=SYSTEM_PROMPT),
    )
```

- [ ] **Step 2: Smoke-test the agent end-to-end**

```python
from skills.registry import REGISTRY
from agent.agent import build_agent
from langchain_core.messages import HumanMessage

REGISTRY.load_all()
agent = build_agent(REGISTRY)

email = "Hi team, please submit your timesheets for week 16 by Friday."
for event in agent.stream(
    {"messages": [HumanMessage(content=email)]},
    stream_mode="updates"
):
    print(event)
```

Expected: you see at minimum two events — one `agent` event with a `tool_calls` entry for `classify_email`, and one `tools` event with the classification result. A final `agent` event with content (the answer) follows.

- [ ] **Step 3: Commit**

```bash
git add agent/agent.py
git commit -m "feat: LangGraph ReAct agent with gemma4:e4b and skill registry"
```

---

## Task 7: Streamlit UI

**Files:**
- Create: `app.py`

- [ ] **Step 1: Create `app.py`**

```python
"""
Streamlit UI for the Email Classifier Agent.

Layout:
  Left sidebar  — lists all registered skills
  Main area     — email input, Run Agent button, ReAct trace, classification badge
"""
import json

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent.agent import build_agent
from skills.registry import REGISTRY

# Load skills once at startup
REGISTRY.load_all()

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Email Classifier Agent",
    page_icon="📧",
    layout="wide",
)

# ── Sidebar: Skills Panel ─────────────────────────────────────────────────────
with st.sidebar:
    st.header("🔧 Available Skills")
    st.caption("Skills are auto-loaded from the `skills/` folder.")
    st.divider()
    for skill in REGISTRY.list_skills():
        with st.expander(f"`{skill['name']}`"):
            st.caption(skill["description"])
    st.divider()

    # Create Skill form
    st.subheader("➕ Create New Skill")
    with st.form("create_skill_form"):
        new_name = st.text_input("Skill name (snake_case)", placeholder="summarize_email")
        new_desc = st.text_input("Description", placeholder="Summarizes an email in one sentence.")
        new_logic = st.text_area("Logic description", placeholder="Return the first sentence of the email.")
        submitted = st.form_submit_button("Create Skill")

    if submitted and new_name.strip():
        tools = {t.name: t for t in REGISTRY.get_tools()}
        if "skill_creator" in tools:
            with st.spinner("Creating skill..."):
                msg = tools["skill_creator"].invoke({
                    "skill_name": new_name,
                    "description": new_desc,
                    "logic_description": new_logic,
                })
            st.success(msg)
            st.rerun()  # Refresh sidebar to show new skill
        else:
            st.error("skill_creator not found in registry.")

# ── Main area ─────────────────────────────────────────────────────────────────
st.title("📧 Email Classifier Agent")
st.caption("Powered by **gemma4:e4b** via Ollama • LangGraph ReAct loop")

email_text = st.text_area(
    "Paste email content",
    height=220,
    placeholder="Dear HR, please find attached the timesheet for week 17...",
)

run_clicked = st.button("▶ Run Agent", type="primary", disabled=not email_text.strip())

BADGE_COLORS = {
    "Timesheet": ("🟦", "#1E88E5"),
    "Employee Import": ("🟩", "#43A047"),
    "Employee Bulk Update": ("🟨", "#F9A825"),
    "Other": ("🟥", "#E53935"),
}

if run_clicked and email_text.strip():
    st.divider()
    st.subheader("🔄 ReAct Trace")

    agent = build_agent(REGISTRY)
    final_category = None

    for event in agent.stream(
        {"messages": [HumanMessage(content=email_text)]},
        stream_mode="updates",
    ):
        # ── Agent turn: Thought + Action or Final Answer ──────────────────
        if "agent" in event:
            for msg in event["agent"].get("messages", []):
                if not isinstance(msg, AIMessage):
                    continue

                raw = msg.content or ""

                # Extract <think>...</think> block (Gemma 4 thinking mode)
                if "<think>" in raw:
                    t_start = raw.index("<think>") + len("<think>")
                    t_end = raw.index("</think>") if "</think>" in raw else len(raw)
                    thought = raw[t_start:t_end].strip()
                    after_think = raw[t_end + len("</think>"):].strip() if "</think>" in raw else ""
                    with st.expander("💭 Thought", expanded=True):
                        st.markdown(thought)
                    raw = after_think

                # Action: tool call
                if msg.tool_calls:
                    for tc in msg.tool_calls:
                        with st.expander(f"⚡ Action — `{tc['name']}`", expanded=True):
                            st.json(tc["args"])

                # Final answer: plain content with no tool calls
                elif raw:
                    with st.expander("✅ Final Answer", expanded=True):
                        st.markdown(raw)

        # ── Tool turn: Observation ─────────────────────────────────────────
        if "tools" in event:
            for msg in event["tools"].get("messages", []):
                if not isinstance(msg, ToolMessage):
                    continue
                with st.expander(f"🔍 Observation — `{msg.name}`", expanded=True):
                    try:
                        obs = json.loads(msg.content)
                        st.json(obs)
                        if "category" in obs:
                            final_category = obs["category"]
                    except (json.JSONDecodeError, TypeError):
                        st.text(msg.content)

    # ── Classification badge ───────────────────────────────────────────────
    if final_category:
        st.divider()
        icon, color = BADGE_COLORS.get(final_category, ("⬜", "#757575"))
        st.markdown(
            f"<div style='padding:16px;border-radius:8px;background:{color}22;"
            f"border-left:6px solid {color};'>"
            f"<span style='font-size:1.4rem;font-weight:700;color:{color}'>"
            f"{icon} {final_category}</span></div>",
            unsafe_allow_html=True,
        )
```

- [ ] **Step 2: Run the Streamlit app and verify manually**

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

Verify:
1. Sidebar shows `classify_email` and `skill_creator` skills.
2. Paste a timesheet email (e.g. *"Hi, please submit your timesheets for this week"*) and click **Run Agent**.
3. You see at least one Thought block, one Action block (`classify_email`), one Observation block with `{category, confidence, reasoning}`, and a Final Answer.
4. A coloured badge appears at the bottom with the correct category.
5. Use the Create Skill form to add a test skill — verify it appears in the sidebar after rerun.

- [ ] **Step 3: Commit**

```bash
git add app.py
git commit -m "feat: Streamlit UI with ReAct trace and classification badge"
```

---

## Task 8: Documentation

**Files:**
- Create: `docs/code_flow.md`
- Create: `README.md`

- [ ] **Step 1: Create `docs/code_flow.md`**

```markdown
# Code Flow & Jargon Guide

## Structured English: What Happens When You Run the Agent

1. **App starts** — `app.py` is loaded by Streamlit. It calls `REGISTRY.load_all()`.
2. **Registry scans** — `SkillRegistry.load_all()` walks `skills/*/SKILL.md`, dynamically imports each skill's `.py` file, finds the `@tool` object, and stores it by name.
3. **User pastes email** — The user types or pastes email text into the Streamlit text area.
4. **User clicks Run Agent** — `app.py` calls `build_agent(REGISTRY)`, which creates a fresh `create_react_agent` with the current list of tools and the Gemma 4 system prompt.
5. **Agent receives input** — The email text is wrapped in a `HumanMessage` and passed to `agent.stream()`.
6. **Thought (Reasoning)** — Gemma 4 starts generating. Because `<|think|>` is in the system prompt, it produces a `<think>...</think>` block. The app parses this and shows it in a "💭 Thought" expander.
7. **Action (Skill invocation)** — The model decides to call `classify_email`. It outputs a structured tool-call JSON. LangGraph intercepts this, stops generation, and routes to the skill. The app shows this in an "⚡ Action" expander.
8. **Skill executes** — `classify_email()` builds a classification prompt, calls `ChatOllama.with_structured_output(EmailClassification)` once, and returns `{category, confidence, reasoning}`.
9. **Observation** — The skill result is returned to the agent as a `ToolMessage`. The app shows this in a "🔍 Observation" expander.
10. **Final Answer** — The model receives the observation and generates a short conclusion. The app shows this in a "✅ Final Answer" expander and renders a coloured badge.
11. **skill_creator flow** — If the user fills the Create Skill form in the sidebar, the `skill_creator` tool is called directly (not via the agent). It writes `skills/<name>/SKILL.md` and `skills/<name>/<name>.py`, calls `REGISTRY.load_all()`, and Streamlit reruns so the new skill appears in the sidebar.

---

## LangGraph / LangChain Jargon Glossary

### LangChain

| Term | Meaning |
|---|---|
| **`@tool`** | A Python decorator that wraps a function into a `StructuredTool` — a LangChain object the agent can discover, read the description of, and call with typed arguments. |
| **`BaseTool` / `StructuredTool`** | Base classes for all LangChain tools. `StructuredTool` validates input arguments against a Pydantic schema derived from the function signature. |
| **`ChatOllama`** | A LangChain chat model class that sends messages to a locally running Ollama server. Drop-in compatible with any other `BaseChatModel` (e.g. `ChatOpenAI`). |
| **`with_structured_output(schema)`** | Method on any chat model that forces the LLM to return output matching a Pydantic schema. Under the hood, uses JSON mode or tool-calling depending on the model. |
| **`HumanMessage` / `AIMessage` / `ToolMessage`** | Typed message classes. `HumanMessage` = user turn, `AIMessage` = model turn (may contain `tool_calls`), `ToolMessage` = the result returned by a tool back to the model. |
| **`SystemMessage`** | A special message injected at the start of every conversation to set the model's persona and instructions. |

### LangGraph

| Term | Meaning |
|---|---|
| **`create_react_agent`** | A LangGraph prebuilt factory that returns a compiled `StateGraph` implementing the ReAct loop: the model alternates between reasoning and calling tools until it produces a final answer. |
| **`StateGraph`** | LangGraph's core abstraction — a directed graph where each node is a function that reads and writes a shared `State` object. Edges define which node runs next. |
| **`State`** | A typed dict (or Pydantic model) that flows through the graph. For a ReAct agent the default state has a `messages` key holding the conversation history. |
| **Node** | A function registered in the graph. `create_react_agent` creates two nodes internally: `agent` (calls the LLM) and `tools` (calls the selected tool). |
| **Edge** | A directed link between nodes. A **conditional edge** from `agent` checks whether the last message has `tool_calls` — if yes, go to `tools`; if no, end the graph. |
| **`stream(input, stream_mode="updates")`** | Runs the graph and yields a dict after each node completes. Key is the node name (`"agent"` or `"tools"`), value is the state update that node produced. |
| **ReAct loop** | Short for Reasoning + Acting. The pattern: (1) model reasons (Thought), (2) model calls a tool (Action), (3) tool result comes back (Observation), repeat until done (Answer). |
| **Thinking mode (`<|think|>`)** | A Gemma 4 feature activated by including the `<|think|>` token in the system prompt. The model wraps its internal reasoning in `<think>...</think>` tags before giving a response, making the chain-of-thought visible. |
```

- [ ] **Step 2: Create `README.md`**

```markdown
# Simple AI Agent — Email Classifier

A LangGraph ReAct agent that classifies emails into four categories using `gemma4:e4b` running locally via Ollama. Built with a Streamlit UI that streams the full reasoning trace (Thought → Action → Observation → Answer) in real time.

## How It Works

1. You paste an email into the UI and click **Run Agent**.
2. A LangGraph ReAct agent powered by `gemma4:e4b` receives the email.
3. The agent reasons about it (shown as a Thought block), then calls the `classify_email` skill.
4. The skill makes a direct structured LLM call and returns `{category, confidence, reasoning}`.
5. The agent reads the result and produces a Final Answer.
6. A colour-coded badge shows the classification.

See [`docs/code_flow.md`](docs/code_flow.md) for a detailed walkthrough and a glossary of LangGraph/LangChain terms.

## Categories

| Category | Description |
|---|---|
| Timesheet | Time tracking, hours submission, timesheet approval |
| Employee Import | Bulk import of new employee records from a file |
| Employee Bulk Update | Bulk update of existing employee records |
| Other | Anything else |

## Prerequisites

- Python 3.11+
- [Ollama](https://ollama.com) installed and running (`ollama serve`)
- `gemma4:e4b` model pulled: `ollama pull gemma4:e4b`

## Installation

```bash
git clone https://github.com/abhinavjp/simple-ai-agent.git
cd simple-ai-agent
pip install -r requirements.txt
```

## Running

```bash
streamlit run app.py
```

Open `http://localhost:8501`.

## Project Structure

```
my-ai-agent/
├── app.py                      # Streamlit entry point
├── agent/
│   ├── agent.py                # LangGraph ReAct agent
│   └── llm.py                  # ChatOllama configuration
├── skills/
│   ├── registry.py             # Auto-discovery + SkillRegistry singleton
│   ├── classify_email/
│   │   ├── SKILL.md
│   │   └── classify.py
│   └── skill_creator/
│       ├── SKILL.md
│       └── creator.py
└── docs/
    └── code_flow.md            # Walkthrough + jargon glossary
```

## Adding a New Skill

**Via the UI:** Use the "➕ Create New Skill" form in the sidebar. The `skill_creator` skill generates the folder, writes `SKILL.md` and a `.py` stub, and registers it live.

**Manually:** Create `skills/<your_skill>/SKILL.md` and `skills/<your_skill>/<your_skill>.py` following the pattern in `skills/classify_email/`. Restart the app (or the registry will pick it up on next `REGISTRY.load_all()` call).
```

- [ ] **Step 3: Commit docs**

```bash
git add docs/code_flow.md README.md
git commit -m "docs: code flow walkthrough, jargon glossary, and README"
```

---

## Task 9: Final Commit and Push to GitHub

- [ ] **Step 1: Verify all files are committed**

```bash
git status
```

Expected: `nothing to commit, working tree clean`.

- [ ] **Step 2: Push to GitHub**

```bash
git push -u origin main
```

If the branch is named `master` instead of `main`:

```bash
git branch -M main
git push -u origin main
```

Expected: all commits pushed. Verify at `https://github.com/abhinavjp/simple-ai-agent`.

---

## Self-Review: Spec Coverage

| Spec requirement | Task covering it |
|---|---|
| LangGraph ReAct agent (`create_react_agent`) | Task 6 |
| `gemma4:e4b` via `ChatOllama`, thinking mode | Tasks 2, 6 |
| Skill system — folder + SKILL.md auto-discovery | Tasks 3, 4, 5 |
| `classify_email` skill — structured output, 4 categories | Task 4 |
| `skill_creator` meta-skill — writes folder, reloads registry | Task 5 |
| Streamlit UI — sidebar, trace, badge | Task 7 |
| `docs/code_flow.md` — structured English + glossary | Task 8 |
| `README.md` | Task 8 |
| Git init + push to GitHub remote | Tasks 1, 9 |
