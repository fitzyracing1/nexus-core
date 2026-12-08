"""nexus-core as an MCP server, so any AI agent can use it. Needs ``pip install 'nexus-core[mcp]'``.

``nexus-core mcp`` or ``python -m nexus_core.mcp`` starts a stdio server. No tool can approve,
reject or execute a queued item: approval is human-only.
"""
from .tools import APPROVAL_CAPABLE_TOOLS, EFFECTS, Toolbox, build_toolbox

__all__ = ["APPROVAL_CAPABLE_TOOLS", "EFFECTS", "Toolbox", "build_toolbox"]
