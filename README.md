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
