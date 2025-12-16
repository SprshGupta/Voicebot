#
# Copyright (c) 2024–2025, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

# import os

# from loguru import logger


import os
import time
import requests
import json
import traceback

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from loguru import logger
import uvicorn


from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from plugins.sarvam.tts import SarvamTTSService
from plugins.ultravox.stt import UltravoxSTTService


# from pipecat.frames.frames import LLMRunFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
# from pipecat.processors.aggregators.openai_llm_context import OpenAILLMContext
# from pipecat.processors.frameworks.rtvi import RTVIConfig, RTVIObserver, RTVIProcessor
from pipecat.serializers.protobuf import ProtobufFrameSerializer
# from pipecat.services.gemini_multimodal_live import GeminiMultimodalLiveLLMService
from pipecat.transports.websocket.server import (
    WebsocketServerParams,
    WebsocketServerTransport,
)

# SYSTEM_INSTRUCTION = f"""
# "You are Gemini Chatbot, a friendly, helpful robot.

# Your goal is to demonstrate your capabilities in a succinct way.

# Your output will be converted to audio so don't include special characters in your answers.

# Respond to what the user said in a creative and helpful way. Keep your responses brief. One or two sentences at most.
# """


# Load .env
load_dotenv(override=True)

# Recommended environment variables for Ultravox 8B:
os.environ.setdefault("VLLM_MAX_MODEL_LEN", "1048")
os.environ.setdefault("VLLM_MAX_NUM_SEQS", "1")
os.environ.setdefault("VLLM_GPU_MEMORY_UTILIZATION", "0.7")
os.environ.setdefault("VLLM_DISABLE_CUSTOM_ALL_REDUCE", "true")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:16")

# Verify env vars
# for var in ["HF_TOKEN", "DAILY_TOKEN", "ELEVENLABS_API_KEY", "ELEVENLABS_VOICE_ID"]:
#     if not os.getenv(var):
#         raise EnvironmentError(f"Environment variable {var} not set!")

for var in ["HF_TOKEN", "DAILY_TOKEN", "SARVAM_API_KEY", "SARVAM_VOICE_ID"]:
    if not os.getenv(var):
        raise EnvironmentError(f"Environment variable {var} not set!")



ultravox_processor = None
# elevenlabs_service = None
sarvam_service = None




########################
# TOOL DEFINITIONS FOR ULTRAVOX
########################
tools = [
    {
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
    },
##### Tjis below is for old API of FAQ TOOL
    # {
    #     "type": "function",
    #     "function": {
    #         "name": "faq_lookup",
    #         "description": "Look up frequently asked questions and answers",
    #         "parameters": {
    #             "type": "object",
    #             "properties": {
    #                 "query": {
    #                     "type": "string",
    #                     "description": "The question or topic to search for in the FAQ"
    #                 }
    #             },
    #             "required": ["query"]
    #         }
    #     }
    # },
##### This is for new API of FAQ TOOL
    {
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
    },
    {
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
]

########################
# TOOL HANDLERS (real HTTP calls)
########################
def get_flight_status(pnr: str, surname: str):
    """Call the Flight Status tool (GET with query params)."""
    try:
        logger.info(f"Calling get_flight_status with PNR: {pnr}, Surname: {surname}")
        url = f"https://intelliconverse.aionos.co/data/api/v1/status/flight-status?pnr={pnr}&surname={surname}"
        headers = {
            "x-api-key": "p8xK4bT7gH9jN2qR5vZ3wA6sD1fL0mC9",
            "Content-Type": "application/json"
        }
        resp = requests.get(url, headers=headers, timeout=10)
        logger.info(f"Flight status response: {resp.status_code}")
        try:
            result = resp.json()
            logger.info(f"Flight status result: {result}")
            return result
        except Exception as e:
            logger.warning(f"Failed to parse JSON response: {e}")
            return {"status_code": resp.status_code, "text": resp.text}
    except Exception as e:
        logger.error(f"get_flight_status error: {e}\n{traceback.format_exc()}")
        return {"error": str(e)}

#### This below is for old API of FAQ TOOL
# def faq_lookup(query: str):
#     """Call the FAQ tool (POST JSON)."""
#     try:
#         logger.info(f"Calling faq_lookup with query: {query}")
#         url = "https://tools.avana.aionos.co/api/v1/faq"
#         headers = {"Content-Type": "application/json"}
#         resp = requests.post(url, headers=headers, json={"query": query}, timeout=10)
#         logger.info(f"FAQ response: {resp.status_code}")
#         try:
#             result = resp.json()
#             logger.info(f"FAQ result: {result}")
#             return result
#         except Exception as e:
#             logger.warning(f"Failed to parse JSON response: {e}")
#             return {"status_code": resp.status_code, "text": resp.text}
#     except Exception as e:
#         logger.error(f"faq_lookup error: {e}\n{traceback.format_exc()}")
#         return {"error": str(e)}

#### This is for new API of FAQ TOOL
def faq_lookup(question: str):
    """Call the FAQ tool (POST JSON)."""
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
    except Exception as e:
        logger.error(f"faq_lookup error: {e}\n{traceback.format_exc()}")
        return {"error": str(e)}

def search_flights(source: str, destination: str, date: str, time: str = "anytime"):
    """Call the Flight Search tool (POST JSON)."""
    try:
        logger.info(f"Calling search_flights: {source} -> {destination} on {date} at {time}")
        url = "https://intelliconverse.aionos.co/data/api/v1/flights/search"
        headers = {
            "x-api-key": "p8xK4bT7gH9jN2qR5vZ3wA6sD1fL0mC9",
            "Content-Type": "application/json"
        }
        resp = requests.post(url, headers=headers, json={
            "source": source,
            "destination": destination,
            "date": date,
            "time": time
        }, timeout=10)
        logger.info(f"Flight search response: {resp.status_code}")
        try:
            result = resp.json()
            logger.info(f"Flight search result: {result}")
            return result
        except Exception as e:
            logger.warning(f"Failed to parse JSON response: {e}")
            return {"status_code": resp.status_code, "text": resp.text}
    except Exception as e:
        logger.error(f"search_flights error: {e}\n{traceback.format_exc()}")
        return {"error": str(e)}

def tool_dispatcher(name: str, arguments: dict):
    """Generic dispatcher called by UltravoxSTTService."""
    logger.info(f"🔧 Tool dispatcher invoked: {name} with arguments: {arguments}")
    
    try:
        if name == "get_flight_status":
            # expected args: {"pnr": "...", "surname": "..."}
            pnr = arguments.get("pnr", "")
            surname = arguments.get("surname", "")
            if not pnr or not surname:
                return {"error": "Missing required parameters: pnr and surname"}
            return get_flight_status(pnr, surname)
            
#### This below is for old API of FAQ TOOL
        # elif name == "faq_lookup":
        #     query = arguments.get("query", "")
        #     if not query:
        #         return {"error": "Missing required parameter: query"}
        #     return faq_lookup(query)
            
#### This is for new API of FAQ TOOL   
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
            
    except Exception as e:
        logger.exception(f"Error in tool_dispatcher: {e}")
        return {"error": f"Tool execution failed: {str(e)}"}



try:
    logger.info("Initializing UltravoxSTTService...")


    ultravox_processor = UltravoxSTTService(
        api_url="http://154.201.127.0:5000/v1/chat/completions",
        model_name="self-hosted",
        temperature=0.1,  # Lower temperature for more consistent tool calling
        max_tokens=300,   # Increased for better responses
        # system_prompt=system_prompt,  # Add system prompt
        tools=tools,      # Explicitly pass tools
        tool_dispatcher=tool_dispatcher,
    )

    logger.info("UltravoxSTTService initialized successfully with tools.")

    # logger.info("Initializing ElevenLabsTTSService...")

    logger.info("Initializing SarvamTTSService...")

    # elevenlabs_service = ElevenLabsTTSService(
    #     api_key=os.getenv("ELEVENLABS_API_KEY", ""),
    #     voice_id=os.getenv("ELEVENLABS_VOICE_ID", ""),
    # )
    sarvam_service = SarvamTTSService(
        api_key=os.getenv("SARVAM_API_KEY", ""),
        voice_id=os.getenv("SARVAM_VOICE_ID", ""),
    )

    logger.info("SarvamTTSService initialized successfully.")
    # logger.info("ElevenLabsTTSService initialized successfully.")

except Exception as e:
    logger.error(f"Exception while initializing services: {e}\n{traceback.format_exc()}")


async def run_bot_websocket_server():
    ws_transport = WebsocketServerTransport(
        params=WebsocketServerParams(
            serializer=ProtobufFrameSerializer(),
            audio_in_enabled=True,
            audio_out_enabled=True,
            add_wav_header=False,
            # vad_analyzer=SileroVADAnalyzer(),
            vad_analyzer=SileroVADAnalyzer(params=VADParams(stop_secs=0.2)),
            session_timeout=60 * 20,  # 3 minutes
        )
    )

    # llm = GeminiMultimodalLiveLLMService(
    #     api_key=os.getenv("GOOGLE_API_KEY"),
    #     voice_id="Puck",  # Aoede, Charon, Fenrir, Kore, Puck
    #     transcribe_model_audio=True,
    #     system_instruction=SYSTEM_INSTRUCTION,
    # )

    # context = OpenAILLMContext(
    #     [
    #         {
    #             "role": "user",
    #             "content": "Start by greeting the user warmly and introducing yourself.",
    #         }
    #     ],
    # )

    # context_aggregator = llm.create_context_aggregator(context)

    # RTVI events for Pipecat client UI
    # rtvi = RTVIProcessor(config=RTVIConfig(config=[]))

    # pipeline = Pipeline(
    #     [
    #         ws_transport.input(),
    #         context_aggregator.user(),
    #         rtvi,
    #         llm,  # LLM
    #         ws_transport.output(),
    #         context_aggregator.assistant(),
    #     ]
    # )


    pipeline = Pipeline(
        [
            ws_transport.input(),
            # context_aggregator.user(),
            # rtvi,
            # llm,  # LLM
            ultravox_processor,
            sarvam_service, 
            # elevenlabs_service,
            ws_transport.output(),
            # context_aggregator.assistant(),
        ]
    )


    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            enable_metrics=True,
            enable_usage_metrics=True,
            enable_tool_calling=True, 
        ),
        # observers=[RTVIObserver(rtvi)],
    )

    @rtvi.event_handler("on_client_ready")
    async def on_client_ready(rtvi):
        logger.info("Pipecat client ready.")
        await rtvi.set_bot_ready()
        # Kick off the conversation.
        await task.queue_frames([LLMRunFrame()])

    @ws_transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info("Pipecat Client connected")

    @ws_transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("Pipecat Client disconnected")
        await task.cancel()

    @ws_transport.event_handler("on_session_timeout")
    async def on_session_timeout(transport, client):
        logger.info(f"Entering in timeout for {client.remote_address}")
        await task.cancel()

    runner = PipelineRunner()

    await runner.run(task)

