# # ################


# ################
########################## This sis the first code which Started workinng for tool call in Stt.py service in ultravox sel-hosted model ######

"""This module implements Ultravox speech-to-text with a hosted model via OpenAI-compatible API.
Extended to support function/tool-calling: it assembles function_call pieces from the streamed
response, calls the provided `tool_dispatcher`, then re-invokes the model (as text) using the
tool result so the model can produce a final natural response.

FIXED VERSION: Now properly supports OpenAI-style tools and tool_calls format.
"""

import os
import sys

# Add project_root/plugins to sys.path so "pipecat" is importable
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


import asyncio
import base64
import json
import os
import time
from typing import AsyncGenerator, List, Optional
import io
import wave
import traceback

import numpy as np
import aiohttp
from loguru import logger

from pipecat.frames.frames import (
    AudioRawFrame,
    CancelFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    StartFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.ai_service import AIService


class AudioBuffer:
    """Buffer to collect audio frames before processing."""

    def __init__(self):
        self.frames: List[AudioRawFrame] = []
        self.started_at: Optional[float] = None
        self.is_processing: bool = False


class HostedUltravoxModel:
    """Model wrapper for hosted Ultravox model via OpenAI-compatible API.
    Supports streaming for audio-based requests and text-based follow-up requests
    (messages_override)."""

    def __init__(
        self,
        api_url: str = "http://154.201.127.0:5000/v1/chat/completions",
        model_name: str = "self-hosted",
    ):
        self.api_url = api_url
        self.model_name = model_name
        self.timeout = aiohttp.ClientTimeout(total=60)

    def _audio_to_wav_base64(self, audio_data: np.ndarray, sample_rate: int = 16000) -> str:
        """Convert audio numpy array to base64-encoded WAV format."""
        if audio_data.size == 0:
            raise ValueError("Empty audio data")

        if audio_data.dtype != np.int16:
            audio_data = audio_data.astype(np.int16)

        wav_buffer = io.BytesIO()

        with wave.open(wav_buffer, 'wb') as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(audio_data.tobytes())

        wav_bytes = wav_buffer.getvalue()
        audio_b64 = base64.b64encode(wav_bytes).decode("utf-8")

        return audio_b64

    async def generate(
        self,
        audio: Optional[np.ndarray] = None,
        text: Optional[str] = None,
        messages_override: Optional[List[dict]] = None,
        temperature: float = 0.2,
        max_tokens: int = 100,
        tools: Optional[List[dict]] = None,
        tool_choice: str = "auto",
        system_prompt: Optional[str] = None,
    ):
        """Generate streaming JSON chunks from model.

        Provide either:
        - audio (np.ndarray)  -> will be sent as input_audio wav base64 (original use)
        - text (str)          -> will be sent as a normal text user message
        - messages_override   -> list of message dicts that will be used as-is (useful for tool result)
        """
        try:
            if messages_override is not None:
                payload_messages = messages_override
            elif text is not None:
                # default_system = system_prompt or "You are a helpful assistant. Provide concise, direct answers using available tool results when provided."
                default_system = system_prompt or "You are a helpful assistant. Provide concise, direct answers using available tool results when provided."
                payload_messages = [
                    {"role": "system", "content": default_system},
                    {"role": "user", "content": text},
                ]
            elif audio is not None:
                audio_b64 = self._audio_to_wav_base64(audio)
                default_system = system_prompt or "You are a helpful assistant. Listen to user input and respond appropriately using available tools when needed."
                payload_messages = [
                    {"role": "system", "content": default_system},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Please listen to the question in this audio and provide a direct answer."},
                            {"type": "input_audio", "input_audio": {"data": audio_b64, "format": "wav"}}
                        ]
                    }
                ]
            else:
                raise ValueError("Either audio, text or messages_override must be provided")

            payload = {
                "model": self.model_name,
                "stream": True,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "messages": payload_messages,
            }

            # Add tools if provided
            if tools:
                payload["tools"] = tools
                payload["tool_choice"] = tool_choice

            logger.debug(f"API payload: {json.dumps(payload, indent=2)}")

            headers = {"Content-Type": "application/json"}

            async with aiohttp.ClientSession(timeout=self.timeout) as session:
                async with session.post(self.api_url, json=payload, headers=headers) as response:
                    if response.status != 200:
                        error_text = await response.text()
                        logger.error(f"API request failed with status {response.status}: {error_text}")
                        raise Exception(f"API error: {response.status} - {error_text}")

                    # stream raw lines (server uses "data: ")
                    async for raw_line in response.content:
                        if not raw_line:
                            continue
                        line_str = raw_line.decode('utf-8').strip()
                        if not line_str:
                            continue
                        if line_str.startswith("data: "):
                            json_data = line_str[6:]
                            if json_data == "[DONE]":
                                break
                            # yield the raw JSON string to the caller
                            yield json_data

        except asyncio.TimeoutError:
            logger.error("Hosted model API request timed out")
            raise
        except Exception as e:
            logger.error(f"Error in hosted model generation: {e}")
            raise


class UltravoxSTTService(AIService):
    """Service to transcribe audio using a hosted Ultravox multimodal model.
    If a tool_dispatcher callable is provided, this service will detect tool_calls
    outputs from the model, dispatch the tool, and re-call the model with the tool-result
    so it can produce a final natural language answer.
    
    FIXED VERSION: Now properly supports OpenAI-style tools and tool_calls format.
    """

    def __init__(
        self,
        *,
        api_url: str = "http://154.201.127.0:5000/v1/chat/completions",
        model_name: str = "self-hosted",
        temperature: float = 0.2,
        max_tokens: int = 100,
        tool_dispatcher=None,
        tools: Optional[List[dict]] = None,
        tool_choice: str = "auto",
        system_prompt: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self._model = HostedUltravoxModel(api_url=api_url, model_name=model_name)
        self._buffer = AudioBuffer()
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._connection_active = False
        self._min_audio_duration = 0.5
        self._tool_dispatcher = tool_dispatcher  # callable(name:str, arguments:dict) -> dict
        self._tools = tools  # Store tools for API requests
        self._tool_choice = tool_choice
        self._system_prompt = system_prompt

        logger.info(f"Initialized UltravoxSTTService with hosted model at: {api_url}")
        if tools:
            logger.info(f"Configured with {len(tools)} tools: {[t['function']['name'] for t in tools]}")

    async def _warm_up_model(self):
        logger.info("Checking hosted Ultravox model connection...")
        try:
            async with aiohttp.ClientSession() as session:
                async with session.head(self._model.api_url, timeout=5) as response:
                    logger.info(f"Hosted model API endpoint is reachable (HTTP {response.status})")
        except Exception as e:
            logger.warning(f"Could not reach hosted model API: {e}")
        finally:
            logger.info("Hosted model connection check completed")

    def can_generate_metrics(self) -> bool:
        return True

    async def start(self, frame: StartFrame):
        await super().start(frame)
        self._connection_active = True
        await self._warm_up_model()
        logger.info("UltravoxSTTService started")

    async def stop(self, frame: EndFrame):
        await super().stop(frame)
        self._connection_active = False
        logger.info("UltravoxSTTService stopped")

    async def cancel(self, frame: CancelFrame):
        await super().cancel(frame)
        self._connection_active = False
        self._buffer = AudioBuffer()
        logger.info("UltravoxSTTService cancelled")

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, UserStartedSpeakingFrame):
            logger.info("Speech started - initializing buffer")
            self._buffer = AudioBuffer()
            self._buffer.started_at = time.time()

        elif isinstance(frame, AudioRawFrame) and self._buffer.started_at is not None:
            self._buffer.frames.append(frame)
            logger.debug(f"Added audio frame to buffer: {len(self._buffer.frames)} frames")

        elif isinstance(frame, UserStoppedSpeakingFrame):
            if self._buffer.frames and not self._buffer.is_processing:
                logger.info(f"Speech ended - processing {len(self._buffer.frames)} audio frames")
                await self.process_generator(self._process_audio_buffer())
                return

        if frame is not None:
            await self.push_frame(frame, direction)

    async def _process_audio_buffer(self) -> AsyncGenerator[Frame, None]:
        """Process collected audio frames with hosted Ultravox and handle tool-calls."""
        try:
            self._buffer.is_processing = True

            if not self._buffer.frames:
                logger.warning("No audio frames to process")
                yield ErrorFrame("No audio frames to process")
                return

            # collect audio numpy arrays
            audio_arrays = []
            total_samples = 0

            for f in self._buffer.frames:
                if hasattr(f, "audio") and f.audio:
                    if isinstance(f.audio, bytes):
                        try:
                            arr = np.frombuffer(f.audio, dtype=np.int16)
                            if arr.size > 0:
                                audio_arrays.append(arr)
                                total_samples += len(arr)
                        except Exception as e:
                            logger.error(f"Error processing bytes audio frame: {e}")
                    elif isinstance(f.audio, np.ndarray) and f.audio.size > 0:
                        if f.audio.dtype != np.int16:
                            arr = f.audio.astype(np.int16)
                            audio_arrays.append(arr)
                            total_samples += len(arr)
                        else:
                            audio_arrays.append(f.audio)
                            total_samples += len(f.audio)

            if not audio_arrays:
                logger.warning("No valid audio data found in frames")
                yield ErrorFrame("No valid audio data found in frames")
                return

            audio_data = np.concatenate(audio_arrays)

            audio_duration = len(audio_data) / 16000
            if audio_duration < self._min_audio_duration:
                logger.warning(f"Audio too short ({audio_duration:.2f}s), skipping processing")
                yield ErrorFrame("Audio too short")
                return

            logger.info(f"Processing {audio_duration:.2f}s of audio ({total_samples} samples)")

            # Start metrics
            try:
                await self.start_ttfb_metrics()
            except Exception:
                pass
            try:
                await self.start_processing_metrics()
            except Exception:
                pass

            yield LLMFullResponseStartFrame()

            # Accumulate transcript text (model stream may chunk content)
            transcript_accum = ""
            response_received = False

            # Variables to collect tool_calls (NEW FORMAT)
            pending_tool_calls = {}  # id -> {function: {name, arguments}}

            # Variables to collect function_call (OLD FORMAT - for backward compatibility)
            function_call_name = None
            function_call_args_fragments = []

            # Primary streaming: send audio -> may return content or tool_calls
            async for response in self._model.generate(
                audio=audio_data,
                temperature=self._temperature,
                max_tokens=self._max_tokens,
                tools=self._tools,  # Pass tools to model
                tool_choice=self._tool_choice,
                system_prompt=self._system_prompt,
            ):
                response_received = True
                # ensure TTFB metrics only stop on first chunk
                try:
                    await self.stop_ttfb_metrics()
                except Exception:
                    pass

                try:
                    chunk = json.loads(response)
                    logger.debug(f"Received chunk: {chunk}")
                except Exception:
                    logger.warning(f"Failed to parse chunk to json: {response[:200]}")
                    continue

                if "choices" in chunk and len(chunk["choices"]) > 0:
                    delta = chunk["choices"][0].get("delta", {})

                    # content excerpts (normal text streaming)
                    if "content" in delta and delta["content"]:
                        new_text = delta["content"]
                        transcript_accum += new_text
                        logger.info(f"Received text from model: {new_text}")
                        yield LLMTextFrame(text=new_text)

                    # NEW FORMAT: tool_calls (OpenAI style)
                    # NEW FORMAT: tool_calls (OpenAI style)
                    if "tool_calls" in delta and delta["tool_calls"]:
                        logger.debug(f"Processing tool_calls delta: {delta['tool_calls']}")
                        for tool_call_delta in delta["tool_calls"]:
                            tool_call_id = tool_call_delta.get("id")
                            index = tool_call_delta.get("index", 0)
                            logger.debug(f"Tool call delta - ID: {tool_call_id}, Index: {index}")
                            
                            # Always use index as the primary key for consistency
                            # This ensures name and arguments go to the same tool call
                            key = f"tool_{index}"
                            logger.debug(f"Using key: '{key}' for tool call")
                            
                            if key not in pending_tool_calls:
                                pending_tool_calls[key] = {
                                    "id": tool_call_id or f"tool_{index}",
                                    "type": "function",
                                    "function": {"name": "", "arguments": ""}
                                }
                                logger.debug(f"Created new tool call entry: {pending_tool_calls[key]}")
                            
                            # Update ID if we get one later
                            if tool_call_id and pending_tool_calls[key]["id"].startswith("tool_"):
                                pending_tool_calls[key]["id"] = tool_call_id
                            
                            if "function" in tool_call_delta:
                                func_delta = tool_call_delta["function"]
                                logger.debug(f"Function delta: {func_delta}")
                                if "name" in func_delta:
                                    pending_tool_calls[key]["function"]["name"] = func_delta["name"]
                                    logger.info(f"Model requested tool: {func_delta['name']}")
                                if "arguments" in func_delta:
                                    # Accumulate arguments properly
                                    old_args = pending_tool_calls[key]["function"]["arguments"]
                                    pending_tool_calls[key]["function"]["arguments"] += func_delta["arguments"]
                                    new_args = pending_tool_calls[key]["function"]["arguments"]
                                    logger.debug(f"Arguments: '{old_args}' + '{func_delta['arguments']}' = '{new_args}'")


                    # OLD FORMAT: function_call (for backward compatibility)
                    elif "function_call" in delta:
                        fc = delta["function_call"]
                        name = fc.get("name")
                        if name:
                            function_call_name = name
                            logger.info(f"Model requested tool (old format): {function_call_name}")
                        args_piece = fc.get("arguments")
                        if args_piece:
                            function_call_args_fragments.append(args_piece)

            # If model never returned anything
            if not response_received:
                logger.error("No response received from hosted model")
                yield ErrorFrame("No response from model")
                try:
                    await self.stop_processing_metrics()
                except Exception:
                    pass
                yield LLMFullResponseEndFrame()
                return

            # Handle tool calls (NEW FORMAT - preferred)
            if pending_tool_calls and self._tool_dispatcher:
                logger.info(f"Processing {len(pending_tool_calls)} tool calls")
                
                tool_results = []
                
                for tool_call_id, tool_call in pending_tool_calls.items():
                    function_name = tool_call["function"]["name"]
                    raw_args = tool_call["function"]["arguments"]
                    
                    logger.info(f"Raw arguments received: '{raw_args}'")
                    
                    # Parse arguments - handle streaming chunks
                    parsed_args = {}
                    if raw_args.strip():
                        try:
                            # First try direct JSON parsing
                            parsed_args = json.loads(raw_args)
                            logger.info(f"Successfully parsed JSON: {parsed_args}")
                        except json.JSONDecodeError as e:
                            logger.warning(f"Failed to parse JSON directly: {e}")
                            logger.info(f"Attempting to fix malformed JSON: '{raw_args}'")
                            # Try to find complete JSON object in the string
                            try:
                                # Look for complete JSON object
                                start_brace = raw_args.find('{')
                                end_brace = raw_args.rfind('}')
                                if start_brace != -1 and end_brace != -1 and end_brace > start_brace:
                                    json_candidate = raw_args[start_brace:end_brace + 1]
                                    logger.info(f"Extracted JSON candidate: '{json_candidate}'")
                                    parsed_args = json.loads(json_candidate)
                                    logger.info(f"Successfully parsed extracted JSON: {parsed_args}")
                                else:
                                    # Fallback: treat as raw text
                                    logger.info("No complete JSON found, treating as raw text")
                                    parsed_args = {"query": raw_args.strip('"')}
                            except Exception as e2:
                                logger.error(f"All JSON parsing attempts failed: {e2}")
                                # Final fallback - extract any text between quotes
                                import re
                                matches = re.findall(r'"([^"]*)"', raw_args)
                                if matches:
                                    query_text = " ".join(matches)
                                    logger.info(f"Extracted text from quotes: '{query_text}'")
                                    parsed_args = {"query": query_text}
                                else:
                                    logger.info(f"Using raw text as query: '{raw_args.strip()}'")
                                    parsed_args = {"query": raw_args.strip()}
                    else:
                        logger.warning("No arguments provided in tool call")
                    
                    logger.info(f"🔧 Dispatching tool '{function_name}' with args: {parsed_args}")
                    
                    # Call the tool dispatcher
                    try:
                        loop = asyncio.get_running_loop()
                        tool_result = await loop.run_in_executor(
                            None, lambda: self._tool_dispatcher(function_name, parsed_args)
                        )
                        logger.info(f"Tool result: {tool_result}")
                    except Exception as e:
                        logger.error(f"Tool dispatcher raised: {e}\n{traceback.format_exc()}")
                        tool_result = {"error": str(e)}
                    
                    # Format for model
                    try:
                        tool_result_str = json.dumps(tool_result, ensure_ascii=False)
                    except Exception:
                        tool_result_str = str(tool_result)
                    
                    tool_results.append({
                        "tool_call_id": tool_call_id,
                        "role": "tool",
                        "name": function_name,
                        "content": tool_result_str
                    })
                
                # Build follow-up messages with tool results - simplified format
                followup_messages = [
                    {
                        "role": "system",
                        "content": "Based on the tool results provided, give a helpful response to the user's question."
                    },
                    {
                        "role": "user", 
                        "content": f"I asked about something and you called the {function_name} tool. The result was: {tool_result_str}. Please provide a helpful response based on this information."
                    }
                ]

                # Get final response from model - no tools needed for follow-up
                async for response in self._model.generate(
                    messages_override=followup_messages,
                    temperature=self._temperature,
                    max_tokens=self._max_tokens,
                    # Don't pass tools for follow-up call
                ):
                    try:
                        chunk = json.loads(response)
                    except Exception:
                        continue
                    if "choices" in chunk and len(chunk["choices"]) > 0:
                        delta = chunk["choices"][0].get("delta", {})
                        if "content" in delta and delta["content"]:
                            new_text = delta["content"]
                            logger.info(f"[final] model -> {new_text}")
                            yield LLMTextFrame(text=new_text)

            # Handle OLD FORMAT function_call for backward compatibility
            elif function_call_name and self._tool_dispatcher:
                raw_args = "".join(function_call_args_fragments).strip()
                parsed_args = {}
                if raw_args:
                    try:
                        parsed_args = json.loads(raw_args)
                    except Exception:
                        try:
                            start = raw_args.find("{")
                            end = raw_args.rfind("}")
                            if start != -1 and end != -1 and end > start:
                                candidate = raw_args[start:end+1]
                                parsed_args = json.loads(candidate)
                            else:
                                parsed_args = {"raw": raw_args}
                        except Exception:
                            parsed_args = {"raw": raw_args}

                logger.info(f"🔧 Dispatching tool (old format) '{function_call_name}' with args: {parsed_args}")

                try:
                    loop = asyncio.get_running_loop()
                    tool_result = await loop.run_in_executor(
                        None, lambda: self._tool_dispatcher(function_call_name, parsed_args)
                    )
                except Exception as e:
                    logger.error(f"Tool dispatcher raised: {e}\n{traceback.format_exc()}")
                    tool_result = {"error": str(e)}

                try:
                    tool_result_str = json.dumps(tool_result, ensure_ascii=False)
                except Exception:
                    tool_result_str = str(tool_result)

                logger.info(f"Tool result: {tool_result_str}")

                followup_messages = [
                    {
                        "role": "system",
                        "content": "Based on the tool results provided, give a helpful response to the user's question."
                    },
                    {
                        "role": "user",
                        "content": f"I used the {function_call_name} tool and got this result: {tool_result_str}. Please provide a helpful response based on this information."
                    }
                ]

                # Get final response - simplified approach
                async for response in self._model.generate(
                    messages_override=followup_messages,
                    temperature=self._temperature,
                    max_tokens=self._max_tokens,
                ):
                    try:
                        chunk = json.loads(response)
                    except Exception:
                        continue
                    if "choices" in chunk and len(chunk["choices"]) > 0:
                        delta = chunk["choices"][0].get("delta", {})
                        if "content" in delta and delta["content"]:
                            new_text = delta["content"]
                            logger.info(f"[final] model -> {new_text}")
                            yield LLMTextFrame(text=new_text)

            # Stop metrics and finish frames
            try:
                await self.stop_processing_metrics()
            except Exception:
                pass

            yield LLMFullResponseEndFrame()

        except Exception as e:
            logger.error(f"Error processing audio buffer: {e}\n{traceback.format_exc()}")
            yield ErrorFrame(f"Processing error: {str(e)}")
        finally:
            self._buffer.is_processing = False
            self._buffer.frames = []
            self._buffer.started_at = None




# ########################## In this  code is Working with tool but it has some issue  for machine learning giving answer we are testing sytem prompts in it ########

# """This module implements Ultravox speech-to-text with a hosted model via OpenAI-compatible API.
# Extended to support function/tool-calling: it assembles function_call pieces from the streamed
# response, calls the provided `tool_dispatcher`, then re-invokes the model (as text) using the
# tool result so the model can produce a final natural response.

# FIXED VERSION: Now properly supports OpenAI-style tools and tool_calls format.
# """

# import asyncio
# import base64
# import json
# import os
# import time
# from typing import AsyncGenerator, List, Optional
# import io
# import wave
# import traceback

# import numpy as np
# import aiohttp
# from loguru import logger

# from pipecat.frames.frames import (
#     AudioRawFrame,
#     CancelFrame,
#     EndFrame,
#     ErrorFrame,
#     Frame,
#     LLMFullResponseEndFrame,
#     LLMFullResponseStartFrame,
#     LLMTextFrame,
#     StartFrame,
#     UserStartedSpeakingFrame,
#     UserStoppedSpeakingFrame,
# )
# from pipecat.processors.frame_processor import FrameDirection
# from pipecat.services.ai_service import AIService


# class AudioBuffer:
#     """Buffer to collect audio frames before processing."""

#     def __init__(self):
#         self.frames: List[AudioRawFrame] = []
#         self.started_at: Optional[float] = None
#         self.is_processing: bool = False


# class HostedUltravoxModel:
#     """Model wrapper for hosted Ultravox model via OpenAI-compatible API.
#     Supports streaming for audio-based requests and text-based follow-up requests
#     (messages_override)."""

#     def __init__(
#         self,
#         api_url: str = "http://154.201.127.0:5000/v1/chat/completions",
#         model_name: str = "self-hosted",
#     ):
#         self.api_url = api_url
#         self.model_name = model_name
#         self.timeout = aiohttp.ClientTimeout(total=60)

#     def _audio_to_wav_base64(self, audio_data: np.ndarray, sample_rate: int = 16000) -> str:
#         """Convert audio numpy array to base64-encoded WAV format."""
#         if audio_data.size == 0:
#             raise ValueError("Empty audio data")

#         if audio_data.dtype != np.int16:
#             audio_data = audio_data.astype(np.int16)

#         wav_buffer = io.BytesIO()

#         with wave.open(wav_buffer, 'wb') as wav_file:
#             wav_file.setnchannels(1)
#             wav_file.setsampwidth(2)
#             wav_file.setframerate(sample_rate)
#             wav_file.writeframes(audio_data.tobytes())

#         wav_bytes = wav_buffer.getvalue()
#         audio_b64 = base64.b64encode(wav_bytes).decode("utf-8")

#         return audio_b64

#     async def generate(
#         self,
#         audio: Optional[np.ndarray] = None,
#         text: Optional[str] = None,
#         messages_override: Optional[List[dict]] = None,
#         temperature: float = 0.2,
#         max_tokens: int = 100,
#         tools: Optional[List[dict]] = None,
#         tool_choice: str = "auto",
#         system_prompt: Optional[str] = None,
#     ):
#         """Generate streaming JSON chunks from model.

#         Provide either:
#         - audio (np.ndarray)  -> will be sent as input_audio wav base64 (original use)
#         - text (str)          -> will be sent as a normal text user message
#         - messages_override   -> list of message dicts that will be used as-is (useful for tool result)
#         """
#         try:
#             if messages_override is not None:
#                 payload_messages = messages_override
#             elif text is not None:
#                 default_system = system_prompt
#                 # default_system = system_prompt or "You are a helpful assistant. Provide concise, direct answers using available tool results when provided."

#                 default_system = system_prompt
#                 # default_system = system_prompt or "You are a helpful assistant. Provide concise, direct answers using available tool results when provided."
#                 payload_messages = [
#                     {"role": "system", "content": default_system},
#                     {"role": "user", "content": text},
#                 ]
#             elif audio is not None:
#                 audio_b64 = self._audio_to_wav_base64(audio)
#                 default_system = system_prompt
#                 # default_system = system_prompt or "You are a helpful assistant. Listen to user input and respond appropriately using available tools when needed."
#                 payload_messages = [
#                     {"role": "system", "content": default_system},
#                     {
#                         "role": "user",
#                         "content": [
#                             {"type": "text", "text": "Please listen to the question in this audio and provide a direct answer."},
#                             {"type": "input_audio", "input_audio": {"data": audio_b64, "format": "wav"}}
#                         ]
#                     }
#                 ]
#             else:
#                 raise ValueError("Either audio, text or messages_override must be provided")

#             payload = {
#                 "model": self.model_name,
#                 "stream": True,
#                 "temperature": temperature,
#                 "max_tokens": max_tokens,
#                 "messages": payload_messages,
#             }

#             # Add tools if provided
#             if tools:
#                 payload["tools"] = tools
#                 payload["tool_choice"] = tool_choice

#             logger.debug(f"API payload: {json.dumps(payload, indent=2)}")

#             headers = {"Content-Type": "application/json"}

#             async with aiohttp.ClientSession(timeout=self.timeout) as session:
#                 async with session.post(self.api_url, json=payload, headers=headers) as response:
#                     if response.status != 200:
#                         error_text = await response.text()
#                         logger.error(f"API request failed with status {response.status}: {error_text}")
#                         raise Exception(f"API error: {response.status} - {error_text}")

#                     # stream raw lines (server uses "data: ")
#                     async for raw_line in response.content:
#                         if not raw_line:
#                             continue
#                         line_str = raw_line.decode('utf-8').strip()
#                         if not line_str:
#                             continue
#                         if line_str.startswith("data: "):
#                             json_data = line_str[6:]
#                             if json_data == "[DONE]":
#                                 break
#                             # yield the raw JSON string to the caller
#                             yield json_data

#         except asyncio.TimeoutError:
#             logger.error("Hosted model API request timed out")
#             raise
#         except Exception as e:
#             logger.error(f"Error in hosted model generation: {e}")
#             raise


# class UltravoxSTTService(AIService):
#     """Service to transcribe audio using a hosted Ultravox multimodal model.
#     If a tool_dispatcher callable is provided, this service will detect tool_calls
#     outputs from the model, dispatch the tool, and re-call the model with the tool-result
#     so it can produce a final natural language answer.
    
#     FIXED VERSION: Now properly supports OpenAI-style tools and tool_calls format.
#     """

#     def __init__(
#         self,
#         *,
#         api_url: str = "http://154.201.127.0:5000/v1/chat/completions",
#         model_name: str = "self-hosted",
#         temperature: float = 0.2,
#         max_tokens: int = 100,
#         tool_dispatcher=None,
#         tools: Optional[List[dict]] = None,
#         tool_choice: str = "auto",
#         system_prompt: Optional[str] = None,
#         **kwargs,
#     ):
#         super().__init__(**kwargs)

#         self._model = HostedUltravoxModel(api_url=api_url, model_name=model_name)
#         self._buffer = AudioBuffer()
#         self._temperature = temperature
#         self._max_tokens = max_tokens
#         self._connection_active = False
#         self._min_audio_duration = 0.5
#         self._tool_dispatcher = tool_dispatcher  # callable(name:str, arguments:dict) -> dict
#         self._tools = tools  # Store tools for API requests
#         self._tool_choice = tool_choice
#         self._system_prompt = system_prompt

#         logger.info(f"Initialized UltravoxSTTService with hosted model at: {api_url}")
#         if tools:
#             logger.info(f"Configured with {len(tools)} tools: {[t['function']['name'] for t in tools]}")

#     async def _warm_up_model(self):
#         logger.info("Checking hosted Ultravox model connection...")
#         try:
#             async with aiohttp.ClientSession() as session:
#                 async with session.head(self._model.api_url, timeout=5) as response:
#                     logger.info(f"Hosted model API endpoint is reachable (HTTP {response.status})")
#         except Exception as e:
#             logger.warning(f"Could not reach hosted model API: {e}")
#         finally:
#             logger.info("Hosted model connection check completed")

#     def can_generate_metrics(self) -> bool:
#         return True

#     async def start(self, frame: StartFrame):
#         await super().start(frame)
#         self._connection_active = True
#         await self._warm_up_model()
#         logger.info("UltravoxSTTService started")

#     async def stop(self, frame: EndFrame):
#         await super().stop(frame)
#         self._connection_active = False
#         logger.info("UltravoxSTTService stopped")

#     async def cancel(self, frame: CancelFrame):
#         await super().cancel(frame)
#         self._connection_active = False
#         self._buffer = AudioBuffer()
#         logger.info("UltravoxSTTService cancelled")

#     async def process_frame(self, frame: Frame, direction: FrameDirection):
#         await super().process_frame(frame, direction)

#         if isinstance(frame, UserStartedSpeakingFrame):
#             logger.info("Speech started - initializing buffer")
#             self._buffer = AudioBuffer()
#             self._buffer.started_at = time.time()

#         elif isinstance(frame, AudioRawFrame) and self._buffer.started_at is not None:
#             self._buffer.frames.append(frame)
#             logger.debug(f"Added audio frame to buffer: {len(self._buffer.frames)} frames")

#         elif isinstance(frame, UserStoppedSpeakingFrame):
#             if self._buffer.frames and not self._buffer.is_processing:
#                 logger.info(f"Speech ended - processing {len(self._buffer.frames)} audio frames")
#                 await self.process_generator(self._process_audio_buffer())
#                 return

#         if frame is not None:
#             await self.push_frame(frame, direction)

#     async def _process_audio_buffer(self) -> AsyncGenerator[Frame, None]:
#         """Process collected audio frames with hosted Ultravox and handle tool-calls."""
#         try:
#             self._buffer.is_processing = True

#             if not self._buffer.frames:
#                 logger.warning("No audio frames to process")
#                 yield ErrorFrame("No audio frames to process")
#                 return

#             # collect audio numpy arrays
#             audio_arrays = []
#             total_samples = 0

#             for f in self._buffer.frames:
#                 if hasattr(f, "audio") and f.audio:
#                     if isinstance(f.audio, bytes):
#                         try:
#                             arr = np.frombuffer(f.audio, dtype=np.int16)
#                             if arr.size > 0:
#                                 audio_arrays.append(arr)
#                                 total_samples += len(arr)
#                         except Exception as e:
#                             logger.error(f"Error processing bytes audio frame: {e}")
#                     elif isinstance(f.audio, np.ndarray) and f.audio.size > 0:
#                         if f.audio.dtype != np.int16:
#                             arr = f.audio.astype(np.int16)
#                             audio_arrays.append(arr)
#                             total_samples += len(arr)
#                         else:
#                             audio_arrays.append(f.audio)
#                             total_samples += len(f.audio)

#             if not audio_arrays:
#                 logger.warning("No valid audio data found in frames")
#                 yield ErrorFrame("No valid audio data found in frames")
#                 return

#             audio_data = np.concatenate(audio_arrays)

#             audio_duration = len(audio_data) / 16000
#             if audio_duration < self._min_audio_duration:
#                 logger.warning(f"Audio too short ({audio_duration:.2f}s), skipping processing")
#                 yield ErrorFrame("Audio too short")
#                 return

#             logger.info(f"Processing {audio_duration:.2f}s of audio ({total_samples} samples)")

#             # Start metrics
#             try:
#                 await self.start_ttfb_metrics()
#             except Exception:
#                 pass
#             try:
#                 await self.start_processing_metrics()
#             except Exception:
#                 pass

#             yield LLMFullResponseStartFrame()

#             # Accumulate transcript text (model stream may chunk content)
#             transcript_accum = ""
#             response_received = False

#             # Variables to collect tool_calls (NEW FORMAT)
#             pending_tool_calls = {}  # id -> {function: {name, arguments}}

#             # Variables to collect function_call (OLD FORMAT - for backward compatibility)
#             function_call_name = None
#             function_call_args_fragments = []

#             # Primary streaming: send audio -> may return content or tool_calls
#             async for response in self._model.generate(
#                 audio=audio_data,
#                 temperature=self._temperature,
#                 max_tokens=self._max_tokens,
#                 tools=self._tools,  # Pass tools to model
#                 tool_choice=self._tool_choice,
#                 system_prompt=self._system_prompt,
#             ):
#                 response_received = True
#                 # ensure TTFB metrics only stop on first chunk
#                 try:
#                     await self.stop_ttfb_metrics()
#                 except Exception:
#                     pass

#                 try:
#                     chunk = json.loads(response)
#                     logger.debug(f"Received chunk: {chunk}")
#                 except Exception:
#                     logger.warning(f"Failed to parse chunk to json: {response[:200]}")
#                     continue

#                 if "choices" in chunk and len(chunk["choices"]) > 0:
#                     delta = chunk["choices"][0].get("delta", {})

#                     # content excerpts (normal text streaming)
#                     if "content" in delta and delta["content"]:
#                         new_text = delta["content"]
#                         transcript_accum += new_text
#                         logger.info(f"Received text from model: {new_text}")
#                         yield LLMTextFrame(text=new_text)

#                     # NEW FORMAT: tool_calls (OpenAI style)
#                     # NEW FORMAT: tool_calls (OpenAI style)
#                     if "tool_calls" in delta and delta["tool_calls"]:
#                         logger.debug(f"Processing tool_calls delta: {delta['tool_calls']}")
#                         for tool_call_delta in delta["tool_calls"]:
#                             tool_call_id = tool_call_delta.get("id")
#                             index = tool_call_delta.get("index", 0)
#                             logger.debug(f"Tool call delta - ID: {tool_call_id}, Index: {index}")
                            
#                             # Always use index as the primary key for consistency
#                             # This ensures name and arguments go to the same tool call
#                             key = f"tool_{index}"
#                             logger.debug(f"Using key: '{key}' for tool call")
                            
#                             if key not in pending_tool_calls:
#                                 pending_tool_calls[key] = {
#                                     "id": tool_call_id or f"tool_{index}",
#                                     "type": "function",
#                                     "function": {"name": "", "arguments": ""}
#                                 }
#                                 logger.debug(f"Created new tool call entry: {pending_tool_calls[key]}")
                            
#                             # Update ID if we get one later
#                             if tool_call_id and pending_tool_calls[key]["id"].startswith("tool_"):
#                                 pending_tool_calls[key]["id"] = tool_call_id
                            
#                             if "function" in tool_call_delta:
#                                 func_delta = tool_call_delta["function"]
#                                 logger.debug(f"Function delta: {func_delta}")
#                                 if "name" in func_delta:
#                                     pending_tool_calls[key]["function"]["name"] = func_delta["name"]
#                                     logger.info(f"Model requested tool: {func_delta['name']}")
#                                 if "arguments" in func_delta:
#                                     # Accumulate arguments properly
#                                     old_args = pending_tool_calls[key]["function"]["arguments"]
#                                     pending_tool_calls[key]["function"]["arguments"] += func_delta["arguments"]
#                                     new_args = pending_tool_calls[key]["function"]["arguments"]
#                                     logger.debug(f"Arguments: '{old_args}' + '{func_delta['arguments']}' = '{new_args}'")


#                     # OLD FORMAT: function_call (for backward compatibility)
#                     elif "function_call" in delta:
#                         fc = delta["function_call"]
#                         name = fc.get("name")
#                         if name:
#                             function_call_name = name
#                             logger.info(f"Model requested tool (old format): {function_call_name}")
#                         args_piece = fc.get("arguments")
#                         if args_piece:
#                             function_call_args_fragments.append(args_piece)

#             # If model never returned anything
#             if not response_received:
#                 logger.error("No response received from hosted model")
#                 yield ErrorFrame("No response from model")
#                 try:
#                     await self.stop_processing_metrics()
#                 except Exception:
#                     pass
#                 yield LLMFullResponseEndFrame()
#                 return

#             # Handle tool calls (NEW FORMAT - preferred)
#             if pending_tool_calls and self._tool_dispatcher:
#                 logger.info(f"Processing {len(pending_tool_calls)} tool calls")
                
#                 tool_results = []
                
#                 for tool_call_id, tool_call in pending_tool_calls.items():
#                     function_name = tool_call["function"]["name"]
#                     raw_args = tool_call["function"]["arguments"]
                    
#                     logger.info(f"Raw arguments received: '{raw_args}'")
                    
#                     # Parse arguments - handle streaming chunks
#                     parsed_args = {}
#                     if raw_args.strip():
#                         try:
#                             # First try direct JSON parsing
#                             parsed_args = json.loads(raw_args)
#                             logger.info(f"Successfully parsed JSON: {parsed_args}")
#                         except json.JSONDecodeError as e:
#                             logger.warning(f"Failed to parse JSON directly: {e}")
#                             logger.info(f"Attempting to fix malformed JSON: '{raw_args}'")
#                             # Try to find complete JSON object in the string
#                             try:
#                                 # Look for complete JSON object
#                                 start_brace = raw_args.find('{')
#                                 end_brace = raw_args.rfind('}')
#                                 if start_brace != -1 and end_brace != -1 and end_brace > start_brace:
#                                     json_candidate = raw_args[start_brace:end_brace + 1]
#                                     logger.info(f"Extracted JSON candidate: '{json_candidate}'")
#                                     parsed_args = json.loads(json_candidate)
#                                     logger.info(f"Successfully parsed extracted JSON: {parsed_args}")
#                                 else:
#                                     # Fallback: treat as raw text
#                                     logger.info("No complete JSON found, treating as raw text")
#                                     parsed_args = {"query": raw_args.strip('"')}
#                             except Exception as e2:
#                                 logger.error(f"All JSON parsing attempts failed: {e2}")
#                                 # Final fallback - extract any text between quotes
#                                 import re
#                                 matches = re.findall(r'"([^"]*)"', raw_args)
#                                 if matches:
#                                     query_text = " ".join(matches)
#                                     logger.info(f"Extracted text from quotes: '{query_text}'")
#                                     parsed_args = {"query": query_text}
#                                 else:
#                                     logger.info(f"Using raw text as query: '{raw_args.strip()}'")
#                                     parsed_args = {"query": raw_args.strip()}
#                     else:
#                         logger.warning("No arguments provided in tool call")
                    
#                     logger.info(f"🔧 Dispatching tool '{function_name}' with args: {parsed_args}")
                    
#                     # Call the tool dispatcher
#                     try:
#                         loop = asyncio.get_running_loop()
#                         tool_result = await loop.run_in_executor(
#                             None, lambda: self._tool_dispatcher(function_name, parsed_args)
#                         )
#                         logger.info(f"Tool result: {tool_result}")
#                     except Exception as e:
#                         logger.error(f"Tool dispatcher raised: {e}\n{traceback.format_exc()}")
#                         tool_result = {"error": str(e)}
                    
#                     # Format for model
#                     try:
#                         tool_result_str = json.dumps(tool_result, ensure_ascii=False)
#                     except Exception:
#                         tool_result_str = str(tool_result)
                    
#                     tool_results.append({
#                         "tool_call_id": tool_call_id,
#                         "role": "tool",
#                         "name": function_name,
#                         "content": tool_result_str
#                     })
                
#                 # Build follow-up messages with tool results - simplified format
#                 followup_messages = [
#                     {
#                         "role": "system",
#                         "content": "Based on the tool results provided, give a helpful response to the user's question."
#                     },
#                     {
#                         "role": "user", 
#                         "content": f"I asked about something and you called the {function_name} tool. The result was: {tool_result_str}. Please provide a helpful response based on this information."
#                     }
#                 ]

#                 # Get final response from model - no tools needed for follow-up
#                 async for response in self._model.generate(
#                     messages_override=followup_messages,
#                     temperature=self._temperature,
#                     max_tokens=self._max_tokens,
#                     # Don't pass tools for follow-up call
#                 ):
#                     try:
#                         chunk = json.loads(response)
#                     except Exception:
#                         continue
#                     if "choices" in chunk and len(chunk["choices"]) > 0:
#                         delta = chunk["choices"][0].get("delta", {})
#                         if "content" in delta and delta["content"]:
#                             new_text = delta["content"]
#                             logger.info(f"[final] model -> {new_text}")
#                             yield LLMTextFrame(text=new_text)

#             # Handle OLD FORMAT function_call for backward compatibility
#             elif function_call_name and self._tool_dispatcher:
#                 raw_args = "".join(function_call_args_fragments).strip()
#                 parsed_args = {}
#                 if raw_args:
#                     try:
#                         parsed_args = json.loads(raw_args)
#                     except Exception:
#                         try:
#                             start = raw_args.find("{")
#                             end = raw_args.rfind("}")
#                             if start != -1 and end != -1 and end > start:
#                                 candidate = raw_args[start:end+1]
#                                 parsed_args = json.loads(candidate)
#                             else:
#                                 parsed_args = {"raw": raw_args}
#                         except Exception:
#                             parsed_args = {"raw": raw_args}

#                 logger.info(f"🔧 Dispatching tool (old format) '{function_call_name}' with args: {parsed_args}")

#                 try:
#                     loop = asyncio.get_running_loop()
#                     tool_result = await loop.run_in_executor(
#                         None, lambda: self._tool_dispatcher(function_call_name, parsed_args)
#                     )
#                 except Exception as e:
#                     logger.error(f"Tool dispatcher raised: {e}\n{traceback.format_exc()}")
#                     tool_result = {"error": str(e)}

#                 try:
#                     tool_result_str = json.dumps(tool_result, ensure_ascii=False)
#                 except Exception:
#                     tool_result_str = str(tool_result)

#                 logger.info(f"Tool result: {tool_result_str}")

#                 followup_messages = [
#                     {
#                         "role": "system",
#                         # "content": "Based on the tool results provided, give a helpful response to the user's question."
#                         "content": f"""
#                         You are an AI assistant for IndiGo Airlines.
#                             - Only respond to queries that are related to airlines, flights, or IndiGo services (e.g., flight status, booking, check-in, baggage, policies, customer support).
#                             - If the user asks about any other topic (such as general knowledge, technology, music, movies, rules, or unrelated questions), do not answer. Instead, reply with:
#                             "I can respond only to queries related to IndiGo"
#                             - For flight or airline-related queries, initiate the tool call as required and provide a helpful response.
#                         """
#                     },
#                     {
#                         "role": "user",
#                         "content": f"I used the {function_call_name} tool and got this result: {tool_result_str}. Please provide a helpful response based on this information."
#                     }
#                 ]

#                 # Get final response - simplified approach
#                 async for response in self._model.generate(
#                     messages_override=followup_messages,
#                     temperature=self._temperature,
#                     max_tokens=self._max_tokens,
#                 ):
#                     try:
#                         chunk = json.loads(response)
#                     except Exception:
#                         continue
#                     if "choices" in chunk and len(chunk["choices"]) > 0:
#                         delta = chunk["choices"][0].get("delta", {})
#                         if "content" in delta and delta["content"]:
#                             new_text = delta["content"]
#                             logger.info(f"[final] model -> {new_text}")
#                             yield LLMTextFrame(text=new_text)

#             # Stop metrics and finish frames
#             try:
#                 await self.stop_processing_metrics()
#             except Exception:
#                 pass

#             yield LLMFullResponseEndFrame()

#         except Exception as e:
#             logger.error(f"Error processing audio buffer: {e}\n{traceback.format_exc()}")
#             yield ErrorFrame(f"Processing error: {str(e)}")
#         finally:
#             self._buffer.is_processing = False
#             self._buffer.frames = []
#             self._buffer.started_at = None



#################




# ######## Below Made it specifically for Airlibne Bot with Tool Calling (Fixed) ##########


# """This module implements Ultravox speech-to-text with a hosted model via OpenAI-compatible API.
# Extended to support function/tool-calling: it assembles function_call pieces from the streamed
# response, calls the provided `tool_dispatcher`, then re-invokes the model (as text) using the
# tool result so the model can produce a final natural response.

# FIXED VERSION: Now properly supports OpenAI-style tools and tool_calls format.
# """

# import asyncio
# import base64
# import json
# import os
# import time
# from typing import AsyncGenerator, List, Optional
# import io
# import wave
# import traceback

# import numpy as np
# import aiohttp
# from loguru import logger

# from pipecat.frames.frames import (
#     AudioRawFrame,
#     CancelFrame,
#     EndFrame,
#     ErrorFrame,
#     Frame,
#     LLMFullResponseEndFrame,
#     LLMFullResponseStartFrame,
#     LLMTextFrame,
#     StartFrame,
#     UserStartedSpeakingFrame,
#     UserStoppedSpeakingFrame,
# )
# from pipecat.processors.frame_processor import FrameDirection
# from pipecat.services.ai_service import AIService


# class AudioBuffer:
#     """Buffer to collect audio frames before processing."""

#     def __init__(self):
#         self.frames: List[AudioRawFrame] = []
#         self.started_at: Optional[float] = None
#         self.is_processing: bool = False


# class HostedUltravoxModel:
#     """Model wrapper for hosted Ultravox model via OpenAI-compatible API.
#     Supports streaming for audio-based requests and text-based follow-up requests
#     (messages_override)."""

#     def __init__(
#         self,
#         api_url: str = "http://154.201.127.0:5000/v1/chat/completions",
#         model_name: str = "self-hosted",
#     ):
#         self.api_url = api_url
#         self.model_name = model_name
#         self.timeout = aiohttp.ClientTimeout(total=60)

#     def _audio_to_wav_base64(self, audio_data: np.ndarray, sample_rate: int = 16000) -> str:
#         """Convert audio numpy array to base64-encoded WAV format."""
#         if audio_data.size == 0:
#             raise ValueError("Empty audio data")

#         if audio_data.dtype != np.int16:
#             audio_data = audio_data.astype(np.int16)

#         wav_buffer = io.BytesIO()

#         with wave.open(wav_buffer, 'wb') as wav_file:
#             wav_file.setnchannels(1)
#             wav_file.setsampwidth(2)
#             wav_file.setframerate(sample_rate)
#             wav_file.writeframes(audio_data.tobytes())

#         wav_bytes = wav_buffer.getvalue()
#         audio_b64 = base64.b64encode(wav_bytes).decode("utf-8")

#         return audio_b64

#     async def generate(
#         self,
#         audio: Optional[np.ndarray] = None,
#         text: Optional[str] = None,
#         messages_override: Optional[List[dict]] = None,
#         temperature: float = 0.2,
#         max_tokens: int = 100,
#         tools: Optional[List[dict]] = None,
#         tool_choice: str = "auto",
#         system_prompt: Optional[str] = None,
#     ):
#         """Generate streaming JSON chunks from model.

#         Provide either:
#         - audio (np.ndarray)  -> will be sent as input_audio wav base64 (original use)
#         - text (str)          -> will be sent as a normal text user message
#         - messages_override   -> list of message dicts that will be used as-is (useful for tool result)
#         """
#         try:
#             if messages_override is not None:
#                 payload_messages = messages_override
#             elif text is not None:
#                 default_system = system_prompt 
#                 payload_messages = [
#                     {"role": "system", "content": default_system},
#                     {"role": "user", "content": text},
#                 ]
#             elif audio is not None:
#                 audio_b64 = self._audio_to_wav_base64(audio)
#                 default_system = system_prompt 
#                 payload_messages = [
#                     {"role": "system", "content": default_system},
#                     {
#                         "role": "user",
#                         "content": [
#                             {"type": "text", "text": "Please listen to the question in this audio and provide a direct answer."},
#                             {"type": "input_audio", "input_audio": {"data": audio_b64, "format": "wav"}}
#                         ]
#                     }
#                 ]
#             else:
#                 raise ValueError("Either audio, text or messages_override must be provided")

#             payload = {
#                 "model": self.model_name,
#                 "stream": True,
#                 "temperature": temperature,
#                 "max_tokens": max_tokens,
#                 "messages": payload_messages,
#             }

#             # Add tools if provided
#             if tools:
#                 payload["tools"] = tools
#                 payload["tool_choice"] = tool_choice

#             logger.debug(f"API payload: {json.dumps(payload, indent=2)}")

#             headers = {"Content-Type": "application/json"}

#             async with aiohttp.ClientSession(timeout=self.timeout) as session:
#                 async with session.post(self.api_url, json=payload, headers=headers) as response:
#                     if response.status != 200:
#                         error_text = await response.text()
#                         logger.error(f"API request failed with status {response.status}: {error_text}")
#                         raise Exception(f"API error: {response.status} - {error_text}")

#                     # stream raw lines (server uses "data: ")
#                     async for raw_line in response.content:
#                         if not raw_line:
#                             continue
#                         line_str = raw_line.decode('utf-8').strip()
#                         if not line_str:
#                             continue
#                         if line_str.startswith("data: "):
#                             json_data = line_str[6:]
#                             if json_data == "[DONE]":
#                                 break
#                             # yield the raw JSON string to the caller
#                             yield json_data

#         except asyncio.TimeoutError:
#             logger.error("Hosted model API request timed out")
#             raise
#         except Exception as e:
#             logger.error(f"Error in hosted model generation: {e}")
#             raise


# class UltravoxSTTService(AIService):
#     """Service to transcribe audio using a hosted Ultravox multimodal model.
#     If a tool_dispatcher callable is provided, this service will detect tool_calls
#     outputs from the model, dispatch the tool, and re-call the model with the tool-result
#     so it can produce a final natural language answer.
    
#     FIXED VERSION: Now properly supports OpenAI-style tools and tool_calls format.
#     """

#     def __init__(
#         self,
#         *,
#         api_url: str = "http://154.201.127.0:5000/v1/chat/completions",
#         model_name: str = "self-hosted",
#         temperature: float = 0.2,
#         max_tokens: int = 100,
#         tool_dispatcher=None,
#         tools: Optional[List[dict]] = None,
#         tool_choice: str = "auto",
#         system_prompt: Optional[str] = None,
#         **kwargs,
#     ):
#         super().__init__(**kwargs)

#         self._model = HostedUltravoxModel(api_url=api_url, model_name=model_name)
#         self._buffer = AudioBuffer()
#         self._temperature = temperature
#         self._max_tokens = max_tokens
#         self._connection_active = False
#         self._min_audio_duration = 0.5
#         self._tool_dispatcher = tool_dispatcher  # callable(name:str, arguments:dict) -> dict
#         self._tools = tools  # Store tools for API requests
#         self._tool_choice = tool_choice
#         self._system_prompt = system_prompt

#         logger.info(f"Initialized UltravoxSTTService with hosted model at: {api_url}")
#         if tools:
#             logger.info(f"Configured with {len(tools)} tools: {[t['function']['name'] for t in tools]}")

#     async def _warm_up_model(self):
#         logger.info("Checking hosted Ultravox model connection...")
#         try:
#             async with aiohttp.ClientSession() as session:
#                 async with session.head(self._model.api_url, timeout=5) as response:
#                     logger.info(f"Hosted model API endpoint is reachable (HTTP {response.status})")
#         except Exception as e:
#             logger.warning(f"Could not reach hosted model API: {e}")
#         finally:
#             logger.info("Hosted model connection check completed")

#     def can_generate_metrics(self) -> bool:
#         return True

#     async def start(self, frame: StartFrame):
#         await super().start(frame)
#         self._connection_active = True
#         await self._warm_up_model()
#         logger.info("UltravoxSTTService started")

#     async def stop(self, frame: EndFrame):
#         await super().stop(frame)
#         self._connection_active = False
#         logger.info("UltravoxSTTService stopped")

#     async def cancel(self, frame: CancelFrame):
#         await super().cancel(frame)
#         self._connection_active = False
#         self._buffer = AudioBuffer()
#         logger.info("UltravoxSTTService cancelled")

#     async def process_frame(self, frame: Frame, direction: FrameDirection):
#         await super().process_frame(frame, direction)

#         if isinstance(frame, UserStartedSpeakingFrame):
#             logger.info("Speech started - initializing buffer")
#             self._buffer = AudioBuffer()
#             self._buffer.started_at = time.time()

#         elif isinstance(frame, AudioRawFrame) and self._buffer.started_at is not None:
#             self._buffer.frames.append(frame)
#             logger.debug(f"Added audio frame to buffer: {len(self._buffer.frames)} frames")

#         elif isinstance(frame, UserStoppedSpeakingFrame):
#             if self._buffer.frames and not self._buffer.is_processing:
#                 logger.info(f"Speech ended - processing {len(self._buffer.frames)} audio frames")
#                 await self.process_generator(self._process_audio_buffer())
#                 return

#         if frame is not None:
#             await self.push_frame(frame, direction)

#     async def _process_audio_buffer(self) -> AsyncGenerator[Frame, None]:
#         """Process collected audio frames with hosted Ultravox and handle tool-calls."""
#         try:
#             self._buffer.is_processing = True

#             if not self._buffer.frames:
#                 logger.warning("No audio frames to process")
#                 yield ErrorFrame("No audio frames to process")
#                 return

#             # collect audio numpy arrays
#             audio_arrays = []
#             total_samples = 0

#             for f in self._buffer.frames:
#                 if hasattr(f, "audio") and f.audio:
#                     if isinstance(f.audio, bytes):
#                         try:
#                             arr = np.frombuffer(f.audio, dtype=np.int16)
#                             if arr.size > 0:
#                                 audio_arrays.append(arr)
#                                 total_samples += len(arr)
#                         except Exception as e:
#                             logger.error(f"Error processing bytes audio frame: {e}")
#                     elif isinstance(f.audio, np.ndarray) and f.audio.size > 0:
#                         if f.audio.dtype != np.int16:
#                             arr = f.audio.astype(np.int16)
#                             audio_arrays.append(arr)
#                             total_samples += len(arr)
#                         else:
#                             audio_arrays.append(f.audio)
#                             total_samples += len(f.audio)

#             if not audio_arrays:
#                 logger.warning("No valid audio data found in frames")
#                 yield ErrorFrame("No valid audio data found in frames")
#                 return

#             audio_data = np.concatenate(audio_arrays)

#             audio_duration = len(audio_data) / 16000
#             if audio_duration < self._min_audio_duration:
#                 logger.warning(f"Audio too short ({audio_duration:.2f}s), skipping processing")
#                 yield ErrorFrame("Audio too short")
#                 return

#             logger.info(f"Processing {audio_duration:.2f}s of audio ({total_samples} samples)")

#             # Start metrics
#             try:
#                 await self.start_ttfb_metrics()
#             except Exception:
#                 pass
#             try:
#                 await self.start_processing_metrics()
#             except Exception:
#                 pass

#             yield LLMFullResponseStartFrame()

#             # Accumulate transcript text (model stream may chunk content)
#             transcript_accum = ""
#             response_received = False

#             # Variables to collect tool_calls (NEW FORMAT)
#             pending_tool_calls = {}  # id -> {function: {name, arguments}}

#             # Variables to collect function_call (OLD FORMAT - for backward compatibility)
#             function_call_name = None
#             function_call_args_fragments = []

#             # Primary streaming: send audio -> may return content or tool_calls
#             async for response in self._model.generate(
#                 audio=audio_data,
#                 temperature=self._temperature,
#                 max_tokens=self._max_tokens,
#                 tools=self._tools,  # Pass tools to model
#                 tool_choice=self._tool_choice,
#                 system_prompt=self._system_prompt,
#             ):
#                 response_received = True
#                 # ensure TTFB metrics only stop on first chunk
#                 try:
#                     await self.stop_ttfb_metrics()
#                 except Exception:
#                     pass

#                 try:
#                     chunk = json.loads(response)
#                     logger.debug(f"Received chunk: {chunk}")
#                 except Exception:
#                     logger.warning(f"Failed to parse chunk to json: {response[:200]}")
#                     continue

#                 if "choices" in chunk and len(chunk["choices"]) > 0:
#                     delta = chunk["choices"][0].get("delta", {})

#                     # content excerpts (normal text streaming)
#                     if "content" in delta and delta["content"]:
#                         new_text = delta["content"]
#                         transcript_accum += new_text
#                         logger.info(f"Received text from model: {new_text}")
#                         yield LLMTextFrame(text=new_text)

#                     # NEW FORMAT: tool_calls (OpenAI style)
#                     # NEW FORMAT: tool_calls (OpenAI style)
#                     if "tool_calls" in delta and delta["tool_calls"]:
#                         logger.debug(f"Processing tool_calls delta: {delta['tool_calls']}")
#                         for tool_call_delta in delta["tool_calls"]:
#                             tool_call_id = tool_call_delta.get("id")
#                             index = tool_call_delta.get("index", 0)
#                             logger.debug(f"Tool call delta - ID: {tool_call_id}, Index: {index}")
                            
#                             # Always use index as the primary key for consistency
#                             # This ensures name and arguments go to the same tool call
#                             key = f"tool_{index}"
#                             logger.debug(f"Using key: '{key}' for tool call")
                            
#                             if key not in pending_tool_calls:
#                                 pending_tool_calls[key] = {
#                                     "id": tool_call_id or f"tool_{index}",
#                                     "type": "function",
#                                     "function": {"name": "", "arguments": ""}
#                                 }
#                                 logger.debug(f"Created new tool call entry: {pending_tool_calls[key]}")
                            
#                             # Update ID if we get one later
#                             if tool_call_id and pending_tool_calls[key]["id"].startswith("tool_"):
#                                 pending_tool_calls[key]["id"] = tool_call_id
                            
#                             if "function" in tool_call_delta:
#                                 func_delta = tool_call_delta["function"]
#                                 logger.debug(f"Function delta: {func_delta}")
#                                 if "name" in func_delta:
#                                     pending_tool_calls[key]["function"]["name"] = func_delta["name"]
#                                     logger.info(f"Model requested tool: {func_delta['name']}")
#                                 if "arguments" in func_delta:
#                                     # Accumulate arguments properly
#                                     old_args = pending_tool_calls[key]["function"]["arguments"]
#                                     pending_tool_calls[key]["function"]["arguments"] += func_delta["arguments"]
#                                     new_args = pending_tool_calls[key]["function"]["arguments"]
#                                     logger.debug(f"Arguments: '{old_args}' + '{func_delta['arguments']}' = '{new_args}'")


#                     # OLD FORMAT: function_call (for backward compatibility)
#                     elif "function_call" in delta:
#                         fc = delta["function_call"]
#                         name = fc.get("name")
#                         if name:
#                             function_call_name = name
#                             logger.info(f"Model requested tool (old format): {function_call_name}")
#                         args_piece = fc.get("arguments")
#                         if args_piece:
#                             function_call_args_fragments.append(args_piece)

#             # If model never returned anything
#             if not response_received:
#                 logger.error("No response received from hosted model")
#                 yield ErrorFrame("No response from model")
#                 try:
#                     await self.stop_processing_metrics()
#                 except Exception:
#                     pass
#                 yield LLMFullResponseEndFrame()
#                 return

#             # Handle tool calls (NEW FORMAT - preferred)
#             if pending_tool_calls and self._tool_dispatcher:
#                 logger.info(f"Processing {len(pending_tool_calls)} tool calls")
                
#                 tool_results = []
                
#                 for tool_call_id, tool_call in pending_tool_calls.items():
#                     function_name = tool_call["function"]["name"]
#                     raw_args = tool_call["function"]["arguments"]
                    
#                     logger.info(f"Raw arguments received: '{raw_args}'")
                    
#                     # Parse arguments - handle streaming chunks
#                     parsed_args = {}
#                     if raw_args.strip():
#                         try:
#                             # First try direct JSON parsing
#                             parsed_args = json.loads(raw_args)
#                             logger.info(f"Successfully parsed JSON: {parsed_args}")
#                         except json.JSONDecodeError as e:
#                             logger.warning(f"Failed to parse JSON directly: {e}")
#                             logger.info(f"Attempting to fix malformed JSON: '{raw_args}'")
#                             # Try to find complete JSON object in the string
#                             try:
#                                 # Look for complete JSON object
#                                 start_brace = raw_args.find('{')
#                                 end_brace = raw_args.rfind('}')
#                                 if start_brace != -1 and end_brace != -1 and end_brace > start_brace:
#                                     json_candidate = raw_args[start_brace:end_brace + 1]
#                                     logger.info(f"Extracted JSON candidate: '{json_candidate}'")
#                                     parsed_args = json.loads(json_candidate)
#                                     logger.info(f"Successfully parsed extracted JSON: {parsed_args}")
#                                 else:
#                                     # Fallback: treat as raw text
#                                     logger.info("No complete JSON found, treating as raw text")
#                                     parsed_args = {"query": raw_args.strip('"')}
#                             except Exception as e2:
#                                 logger.error(f"All JSON parsing attempts failed: {e2}")
#                                 # Final fallback - extract any text between quotes
#                                 import re
#                                 matches = re.findall(r'"([^"]*)"', raw_args)
#                                 if matches:
#                                     query_text = " ".join(matches)
#                                     logger.info(f"Extracted text from quotes: '{query_text}'")
#                                     parsed_args = {"query": query_text}
#                                 else:
#                                     logger.info(f"Using raw text as query: '{raw_args.strip()}'")
#                                     parsed_args = {"query": raw_args.strip()}
#                     else:
#                         logger.warning("No arguments provided in tool call")
                    
#                     logger.info(f"🔧 Dispatching tool '{function_name}' with args: {parsed_args}")
                    
#                     # Call the tool dispatcher
#                     try:
#                         loop = asyncio.get_running_loop()
#                         tool_result = await loop.run_in_executor(
#                             None, lambda: self._tool_dispatcher(function_name, parsed_args)
#                         )
#                         logger.info(f"Tool result: {tool_result}")
#                     except Exception as e:
#                         logger.error(f"Tool dispatcher raised: {e}\n{traceback.format_exc()}")
#                         tool_result = {"error": str(e)}
                    
#                     # Format for model
#                     try:
#                         tool_result_str = json.dumps(tool_result, ensure_ascii=False)
#                     except Exception:
#                         tool_result_str = str(tool_result)
                    
#                     tool_results.append({
#                         "tool_call_id": tool_call_id,
#                         "role": "tool",
#                         "name": function_name,
#                         "content": tool_result_str
#                     })
                
#                 # Build follow-up messages with tool results - simplified format
#                 followup_messages = [
#                     {
#                         "role": "system",
#                         "content": "You are an airline customer service assistant. Use the tool results to provide a helpful response about the airline/flight query. If there was an error with the tool, apologize and ask for the correct information needed."
#                     },
#                     {
#                         "role": "user", 
#                         "content": f"I asked about a flight-related question and you called the {function_name} tool. The result was: {tool_result_str}. Please provide a helpful response based on this information."
#                     }
#                 ]

#                 # Get final response from model - no tools needed for follow-up
#                 async for response in self._model.generate(
#                     messages_override=followup_messages,
#                     temperature=self._temperature,
#                     max_tokens=self._max_tokens,
#                     # Don't pass tools for follow-up call
#                 ):
#                     try:
#                         chunk = json.loads(response)
#                     except Exception:
#                         continue
#                     if "choices" in chunk and len(chunk["choices"]) > 0:
#                         delta = chunk["choices"][0].get("delta", {})
#                         if "content" in delta and delta["content"]:
#                             new_text = delta["content"]
#                             logger.info(f"[final] model -> {new_text}")
#                             yield LLMTextFrame(text=new_text)

#             # Handle OLD FORMAT function_call for backward compatibility
#             elif function_call_name and self._tool_dispatcher:
#                 raw_args = "".join(function_call_args_fragments).strip()
#                 parsed_args = {}
#                 if raw_args:
#                     try:
#                         parsed_args = json.loads(raw_args)
#                     except Exception:
#                         try:
#                             start = raw_args.find("{")
#                             end = raw_args.rfind("}")
#                             if start != -1 and end != -1 and end > start:
#                                 candidate = raw_args[start:end+1]
#                                 parsed_args = json.loads(candidate)
#                             else:
#                                 parsed_args = {"raw": raw_args}
#                         except Exception:
#                             parsed_args = {"raw": raw_args}

#                 logger.info(f"🔧 Dispatching tool (old format) '{function_call_name}' with args: {parsed_args}")

#                 try:
#                     loop = asyncio.get_running_loop()
#                     tool_result = await loop.run_in_executor(
#                         None, lambda: self._tool_dispatcher(function_call_name, parsed_args)
#                     )
#                 except Exception as e:
#                     logger.error(f"Tool dispatcher raised: {e}\n{traceback.format_exc()}")
#                     tool_result = {"error": str(e)}

#                 try:
#                     tool_result_str = json.dumps(tool_result, ensure_ascii=False)
#                 except Exception:
#                     tool_result_str = str(tool_result)

#                 logger.info(f"Tool result: {tool_result_str}")

#                 followup_messages = [
#                     {
#                         "role": "system",
#                         "content": "You are an airline customer service assistant. Use the tool results to provide a helpful response about the airline/flight query. If there was an error, apologize and ask for the correct information."
#                     },
#                     {
#                         "role": "user",
#                         "content": f"I used the {function_call_name} tool for a flight-related question and got this result: {tool_result_str}. Please provide a helpful response based on this information."
#                     }
#                 ]

#                 # Get final response - simplified approach
#                 async for response in self._model.generate(
#                     messages_override=followup_messages,
#                     temperature=self._temperature,
#                     max_tokens=self._max_tokens,
#                 ):
#                     try:
#                         chunk = json.loads(response)
#                     except Exception:
#                         continue
#                     if "choices" in chunk and len(chunk["choices"]) > 0:
#                         delta = chunk["choices"][0].get("delta", {})
#                         if "content" in delta and delta["content"]:
#                             new_text = delta["content"]
#                             logger.info(f"[final] model -> {new_text}")
#                             yield LLMTextFrame(text=new_text)

#             # Stop metrics and finish frames
#             try:
#                 await self.stop_processing_metrics()
#             except Exception:
#                 pass

#             yield LLMFullResponseEndFrame()

#         except Exception as e:
#             logger.error(f"Error processing audio buffer: {e}\n{traceback.format_exc()}")
#             yield ErrorFrame(f"Processing error: {str(e)}")
#         finally:
#             self._buffer.is_processing = False
#             self._buffer.frames = []
#             self._buffer.started_at = None







