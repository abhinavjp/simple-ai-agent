"""
Streamlit UI for the Email Classifier Agent.

Layout:
  Left sidebar  — lists all registered skills
  Main area     — email input, Run Agent button, ReAct trace, classification badge
"""
import html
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
            f"{icon} {html.escape(final_category)}</span></div>",
            unsafe_allow_html=True,
        )
