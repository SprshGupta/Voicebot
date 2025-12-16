"""
Tool handlers for external API calls.

This module contains the implementation of tool handlers that make
HTTP requests to external services.
"""
import requests
import traceback
from typing import Dict, Any
from loguru import logger


class ToolExecutionError(Exception):
    """Exception raised when tool execution fails"""
    pass


def get_flight_status(pnr: str, surname: str) -> Dict[str, Any]:
    """
    Call the Flight Status tool (GET with query params).
    
    Args:
        pnr: Passenger Name Record number
        surname: Passenger's surname
        
    Returns:
        Flight status information
        
    Raises:
        ToolExecutionError: If the API call fails
    """
    try:
        logger.info(f"Calling get_flight_status with PNR: {pnr}, Surname: {surname}")
        
        url = f"https://intelliconverse.aionos.co/data/api/v1/status/flight-status"
        params = {"pnr": pnr, "surname": surname}
        headers = {
            "x-api-key": "p8xK4bT7gH9jN2qR5vZ3wA6sD1fL0mC9",
            "Content-Type": "application/json"
        }
        
        resp = requests.get(url, params=params, headers=headers, timeout=10)
        logger.info(f"Flight status response: {resp.status_code}")
        
        try:
            result = resp.json()
            logger.info(f"Flight status result: {result}")
            return result
        except Exception as e:
            logger.warning(f"Failed to parse JSON response: {e}")
            return {"status_code": resp.status_code, "text": resp.text}
            
    except requests.Timeout:
        logger.error(f"Flight status API timeout for PNR: {pnr}")
        raise ToolExecutionError(f"Flight status API timeout")
    except Exception as e:
        logger.error(f"get_flight_status error: {e}\n{traceback.format_exc()}")
        raise ToolExecutionError(f"Failed to get flight status: {str(e)}")


def faq_lookup(question: str) -> Dict[str, Any]:
    """
    Call the FAQ tool (POST JSON).
    
    Args:
        question: The question to search for in the FAQ
        
    Returns:
        FAQ answer information
        
    Raises:
        ToolExecutionError: If the API call fails
    """
    try:
        logger.info(f"Calling faq_lookup with question: {question}")
        
        url = "https://dev.intelliconverse.aionos.co/rag/query"
        headers = {
            "x-api-key": "7fA4kQ2zP9xV1mB",
            "Content-Type": "application/json"
        }
        
        resp = requests.post(url, headers=headers, json={"question": question}, timeout=10)
        logger.info(f"FAQ response: {resp.status_code}")
        
        try:
            result = resp.json()
            logger.info(f"FAQ result: {result}")
            return result
        except Exception as e:
            logger.warning(f"Failed to parse JSON response: {e}")
            return {"status_code": resp.status_code, "text": resp.text}
            
    except requests.Timeout:
        logger.error(f"FAQ API timeout for question: {question}")
        raise ToolExecutionError(f"FAQ API timeout")
    except Exception as e:
        logger.error(f"faq_lookup error: {e}\n{traceback.format_exc()}")
        raise ToolExecutionError(f"Failed to lookup FAQ: {str(e)}")


def search_flights(source: str, destination: str, date: str, time: str = "anytime") -> Dict[str, Any]:
    """
    Call the Flight Search tool (POST JSON).
    
    Args:
        source: Departure city or airport code
        destination: Arrival city or airport code
        date: Travel date in YYYY-MM-DD format
        time: Preferred time of day (default: "anytime")
        
    Returns:
        Flight search results
        
    Raises:
        ToolExecutionError: If the API call fails
    """
    try:
        logger.info(f"Calling search_flights: {source} -> {destination} on {date} at {time}")
        
        url = "https://intelliconverse.aionos.co/data/api/v1/flights/search"
        headers = {
            "x-api-key": "p8xK4bT7gH9jN2qR5vZ3wA6sD1fL0mC9",
            "Content-Type": "application/json"
        }
        payload = {
            "source": source,
            "destination": destination,
            "date": date,
            "time": time
        }
        
        resp = requests.post(url, headers=headers, json=payload, timeout=10)
        logger.info(f"Flight search response: {resp.status_code}")
        
        try:
            result = resp.json()
            logger.info(f"Flight search result: {result}")
            return result
        except Exception as e:
            logger.warning(f"Failed to parse JSON response: {e}")
            return {"status_code": resp.status_code, "text": resp.text}
            
    except requests.Timeout:
        logger.error(f"Flight search API timeout for {source} -> {destination}")
        raise ToolExecutionError(f"Flight search API timeout")
    except Exception as e:
        logger.error(f"search_flights error: {e}\n{traceback.format_exc()}")
        raise ToolExecutionError(f"Failed to search flights: {str(e)}")


def tool_dispatcher(name: str, arguments: dict) -> Dict[str, Any]:
    """
    Generic dispatcher called by UltravoxSTTService.
    
    Args:
        name: Tool name to execute
        arguments: Tool arguments
        
    Returns:
        Tool execution result
    """
    logger.info(f"🔧 Tool dispatcher invoked: {name} with arguments: {arguments}")
    
    try:
        if name == "get_flight_status":
            pnr = arguments.get("pnr", "")
            surname = arguments.get("surname", "")
            
            if not pnr or not surname:
                return {"error": "Missing required parameters: pnr and surname"}
            
            return get_flight_status(pnr, surname)
            
        elif name == "faq_lookup":
            question = arguments.get("question", "")
            
            if not question:
                return {"error": "Missing required parameter: question"}
            
            return faq_lookup(question)
            
        elif name == "search_flights":
            source = arguments.get("source", "")
            destination = arguments.get("destination", "")
            date = arguments.get("date", "")
            time_pref = arguments.get("time", "anytime")
            
            if not source or not destination or not date:
                return {"error": "Missing required parameters: source, destination, and date"}
            
            return search_flights(source, destination, date, time_pref)
            
        else:
            logger.error(f"Unknown tool requested: {name}")
            return {"error": f"Unknown tool: {name}"}
            
    except ToolExecutionError as e:
        logger.error(f"Tool execution error: {e}")
        return {"error": str(e)}
    except Exception as e:
        logger.exception(f"Unexpected error in tool_dispatcher: {e}")
        return {"error": f"Tool execution failed: {str(e)}"}
