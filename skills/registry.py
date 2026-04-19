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
