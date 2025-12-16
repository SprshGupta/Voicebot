"""
Tool definitions for the Genesys-Pipecat bridge.

This module contains OpenAI function calling tool definitions.
"""

# Flight status tool
FLIGHT_STATUS_TOOL = {
    "type": "function",
    "function": {
        "name": "get_flight_status",
        "description": "Get flight status information using PNR and passenger surname",
        "parameters": {
            "type": "object",
            "properties": {
                "pnr": {
                    "type": "string",
                    "description": "The PNR (Passenger Name Record) number"
                },
                "surname": {
                    "type": "string", 
                    "description": "The passenger's surname"
                }
            },
            "required": ["pnr", "surname"]
        }
    }
}

# FAQ lookup tool
FAQ_LOOKUP_TOOL = {
    "type": "function",
    "function": {
        "name": "faq_lookup",
        "description": "Look up frequently asked questions and answers",
        "parameters": {
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "The question or topic to search for in the FAQ"
                }
            },
            "required": ["question"]
        }
    }
}

# Flight search tool
FLIGHT_SEARCH_TOOL = {
    "type": "function", 
    "function": {
        "name": "search_flights",
        "description": "Search for available flights between two locations",
        "parameters": {
            "type": "object",
            "properties": {
                "source": {
                    "type": "string",
                    "description": "The departure city or airport code"
                },
                "destination": {
                    "type": "string",
                    "description": "The arrival city or airport code"
                },
                "date": {
                    "type": "string",
                    "description": "The travel date in YYYY-MM-DD format"
                },
                "time": {
                    "type": "string",
                    "description": "Preferred time of day (morning, afternoon, evening, or anytime)",
                    "default": "anytime"
                }
            },
            "required": ["source", "destination", "date"]
        }
    }
}

# All tools combined
ALL_TOOLS = [
    FLIGHT_STATUS_TOOL,
    FAQ_LOOKUP_TOOL,
    FLIGHT_SEARCH_TOOL
]
