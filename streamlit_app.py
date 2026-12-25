"""Streamlit entry point for Maestro - Multi-MCP Agent Router."""

from pathlib import Path
import runpy

APP_PATH = (
    Path(__file__).resolve().parent
    / "multi-mcp-agent-router-main"
    / "agent_forge.py"
)

runpy.run_path(str(APP_PATH), run_name="__main__")
