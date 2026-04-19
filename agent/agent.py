"""
Builds the LangGraph ReAct agent.

create_react_agent wires the LLM to the skill registry tools and runs
the Thought → Action → Observation → Answer loop automatically.
The <|think|> token in the system prompt activates Gemma 4's internal
chain-of-thought, which surfaces as <think>...</think> blocks in the stream.
"""
from langchain_core.messages import SystemMessage
from langgraph.prebuilt import create_react_agent

from agent.config import LLMConfig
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


def build_agent(registry: SkillRegistry, config: LLMConfig):
    """Return a compiled LangGraph ReAct agent loaded with all registered skills."""
    llm = get_llm(config)
    tools = registry.get_tools()
    return create_react_agent(
        model=llm,
        tools=tools,
        prompt=SystemMessage(content=SYSTEM_PROMPT),
    )
