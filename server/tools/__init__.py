"""
Tools package for Genesys-Pipecat bridge.

This package contains tool definitions and handlers for external API calls.
"""

from .definitions import ALL_TOOLS, FLIGHT_STATUS_TOOL, FAQ_LOOKUP_TOOL, FLIGHT_SEARCH_TOOL
from .handlers import tool_dispatcher, get_flight_status, faq_lookup, search_flights, ToolExecutionError

__all__ = [
    # Definitions
    'ALL_TOOLS',
    'FLIGHT_STATUS_TOOL',
    'FAQ_LOOKUP_TOOL',
    'FLIGHT_SEARCH_TOOL',
    # Handlers
    'tool_dispatcher',
    'get_flight_status',
    'faq_lookup',
    'search_flights',
    'ToolExecutionError',
]
