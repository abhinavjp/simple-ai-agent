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
| **Thinking mode (`<\|think\|>`)** | A Gemma 4 feature activated by including the `<\|think\|>` token in the system prompt. The model wraps its internal reasoning in `<think>...</think>` tags before giving a response, making the chain-of-thought visible. |
