
######### SAVE WHISPER AUDIO BEFORE TRANSCRIPTION ##########
############### This is Testing the Whisper Parallel STT fo Trancription Save the audio before sending to whisper For Testing


"""This module implements Ultravox speech-to-text with a hosted model via OpenAI-compatible API.
Extended to support function/tool-calling and Whisper transcription for chat history.
"""

import asyncio
import base64
import json
import os
import time
from typing import AsyncGenerator, List, Optional, Tuple
import io
import wave
import traceback
from datetime import datetime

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
    TranscriptionFrame,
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


class WhisperTranscriptionService:
    """Service to transcribe audio using hosted Whisper model."""
    
    def __init__(self, api_url: str = "http://45.194.2.197:5001/transcribe", save_audio_for_testing: bool = True):
        self.api_url = api_url
        self.timeout = aiohttp.ClientTimeout(total=30)
        self.save_audio_for_testing = save_audio_for_testing
        
        # Create output directory for testing
        if self.save_audio_for_testing:
            self.output_dir = "whisper_output"
            os.makedirs(self.output_dir, exist_ok=True)
            logger.info(f"Created whisper output directory: {self.output_dir}")
    
    def _save_audio_for_testing(self, wav_bytes: bytes, audio_data: np.ndarray, sample_rate: int = 16000):
        """Save WAV file for testing purposes."""
        if not self.save_audio_for_testing:
            return
        
        try:
            # Generate timestamp for filename
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            
            # Save WAV file
            wav_filename = f"{self.output_dir}/audio_{timestamp}.wav"
            with open(wav_filename, 'wb') as f:
                f.write(wav_bytes)
            
            # Save metadata as JSON
            metadata = {
                "timestamp": timestamp,
                "filename": wav_filename,
                "sample_rate": sample_rate,
                "audio_duration": len(audio_data) / sample_rate,
                "num_samples": len(audio_data),
                "data_type": str(audio_data.dtype),
                "min_amplitude": float(np.min(audio_data)),
                "max_amplitude": float(np.max(audio_data)),
                "mean_amplitude": float(np.mean(audio_data)),
                "file_size_bytes": len(wav_bytes),
                "api_endpoint": self.api_url
            }
            
            metadata_filename = f"{self.output_dir}/audio_{timestamp}.json"
            with open(metadata_filename, 'w') as f:
                json.dump(metadata, f, indent=2)
            
            logger.info(f"✅ Saved audio for testing: {wav_filename}")
            logger.info(f"  Duration: {metadata['audio_duration']:.2f}s")
            logger.info(f"  Size: {len(wav_bytes)} bytes")
            
            # Also save raw numpy data for deeper analysis
            np_filename = f"{self.output_dir}/audio_{timestamp}.npy"
            np.save(np_filename, audio_data)
            
        except Exception as e:
            logger.error(f"Failed to save audio for testing: {e}")
    
    async def transcribe_audio(self, audio_data: np.ndarray, sample_rate: int = 16000) -> str:
        """Transcribe audio using Whisper model."""
        try:
            # Convert audio to WAV bytes
            if audio_data.size == 0:
                logger.warning("Empty audio data provided to Whisper")
                return ""
            
            if audio_data.dtype != np.int16:
                audio_data = audio_data.astype(np.int16)
            
            wav_buffer = io.BytesIO()
            with wave.open(wav_buffer, 'wb') as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(sample_rate)
                wav_file.writeframes(audio_data.tobytes())
            
            wav_bytes = wav_buffer.getvalue()
            logger.info(f"Created WAV buffer of {len(wav_bytes)} bytes for Whisper")
            
            # ✅ SAVE AUDIO FOR TESTING
            if self.save_audio_for_testing:
                self._save_audio_for_testing(wav_bytes, audio_data, sample_rate)
            
            # Send to Whisper API
            async with aiohttp.ClientSession(timeout=self.timeout) as session:
                form_data = aiohttp.FormData()
                form_data.add_field('file', wav_bytes, filename='audio.wav', content_type='audio/wav')
                
                logger.info(f"Sending audio to Whisper API at {self.api_url}")
                async with session.post(self.api_url, data=form_data) as response:
                    response_text = await response.text()
                    logger.info(f"Whisper API response status: {response.status}")
                    logger.info(f"Whisper API response text: {response_text[:200]}...")
                    
                    # Save API response for testing
                    if self.save_audio_for_testing and response_text:
                        try:
                            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                            response_filename = f"{self.output_dir}/response_{timestamp}.txt"
                            with open(response_filename, 'w') as f:
                                f.write(f"Status: {response.status}\n")
                                f.write(f"Response:\n{response_text}\n")
                            logger.info(f"✅ Saved API response: {response_filename}")
                        except Exception as e:
                            logger.error(f"Failed to save API response: {e}")
                    
                    if response.status == 200:
                        try:
                            result = await response.json()
                            logger.info(f"Whisper JSON response: {result}")
                            
                            # Try different possible response formats
                            transcription = ""
                            if isinstance(result, str):
                                transcription = result.strip()
                            elif isinstance(result, dict):
                                # Try common keys
                                for key in ['text', 'transcription', 'result', 'transcript']:
                                    if key in result:
                                        transcription = str(result[key]).strip()
                                        break
                            elif isinstance(result, list) and len(result) > 0:
                                transcription = str(result[0]).strip()
                            
                            if transcription:
                                logger.info(f"Whisper transcription successful: {transcription}")
                            else:
                                logger.warning(f"Whisper returned empty transcription from result: {result}")
                            
                            return transcription
                        except json.JSONDecodeError as e:
                            logger.error(f"Failed to parse Whisper JSON response: {e}")
                            logger.info(f"Raw response: {response_text}")
                            # If it's not JSON, maybe it's plain text
                            if response_text.strip():
                                return response_text.strip()
                            return ""
                    else:
                        logger.error(f"Whisper API error {response.status}: {response_text}")
                        return ""
                        
        except asyncio.TimeoutError:
            logger.error("Whisper API request timed out")
            return ""
        except aiohttp.ClientError as e:
            logger.error(f"Whisper API connection error: {e}")
            return ""
        except Exception as e:
            logger.error(f"Whisper transcription error: {e}")
            logger.error(traceback.format_exc())
            return ""


class HostedUltravoxModel:
    """Model wrapper for hosted Ultravox model via OpenAI-compatible API."""
    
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
        conversation_messages: Optional[List[dict]] = None,
        temperature: float = 0.2,
        max_tokens: int = 100,
        tools: Optional[List[dict]] = None,
        tool_choice: str = "auto",
        system_prompt: Optional[str] = None,
    ):
        """Generate streaming JSON chunks from model."""
        try:
            # If messages_override is explicitly provided, use it as-is.
            if messages_override is not None:
                payload_messages = messages_override
            else:
                # Start with a copy of conversation_messages (if any)
                payload_messages = list(conversation_messages) if conversation_messages else []
                
                # If a system_prompt is provided for this call, replace any existing system messages
                if system_prompt:
                    payload_messages = [m for m in payload_messages if m.get("role") != "system"]
                    payload_messages.insert(0, {"role": "system", "content": system_prompt})
                else:
                    # Ensure there is at least one system message
                    has_system = any(m.get("role") == "system" for m in payload_messages)
                    if not has_system:
                        default_system = (
                            "You are a helpful assistant. Provide concise, direct answers using available tool results when provided."
                        )
                        payload_messages.insert(0, {"role": "system", "content": default_system})
                
                # Append the user input (text or audio) to payload_messages
                if text is not None:
                    payload_messages.append({"role": "user", "content": text})
                elif audio is not None:
                    audio_b64 = self._audio_to_wav_base64(audio)
                    payload_messages.append(
                        {
                            "role": "user",
                            "content": [
                                {"type": "input_audio", "input_audio": {"data": audio_b64, "format": "wav"}}
                            ]
                        }
                    )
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
    Uses Whisper for transcription of user audio for chat history while maintaining
    Ultravox for voice modularity features.
    """
    
    def __init__(
        self,
        *,
        api_url: str = "http://154.201.127.0:5000/v1/chat/completions",
        whisper_api_url: str = "http://45.194.2.197:5001/transcribe",
        model_name: str = "self-hosted",
        temperature: float = 0.2,
        max_tokens: int = 100,
        tool_dispatcher=None,
        tools: Optional[List[dict]] = None,
        tool_choice: str = "auto",
        system_prompt: Optional[str] = None,
        save_whisper_audio_for_testing: bool = True,  # ✅ New parameter
        **kwargs,
    ):
        super().__init__(**kwargs)
        
        self._model = HostedUltravoxModel(api_url=api_url, model_name=model_name)
        self._whisper_service = WhisperTranscriptionService(
            api_url=whisper_api_url,
            save_audio_for_testing=save_whisper_audio_for_testing  # ✅ Pass parameter
        )
        self._buffer = AudioBuffer()
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._connection_active = False
        self._min_audio_duration = 0.5
        self._tool_dispatcher = tool_dispatcher  # callable(name:str, arguments:dict) -> dict
        self._tools = tools  # Store tools for API requests
        self._tool_choice = tool_choice
        self._system_prompt = system_prompt
        
        # Chat history stored as OpenAI-like messages: {"role":..., "content":...}
        # Tool messages will use role="tool" and include a "name" field.
        self._chat_history: List[dict] = []
        
        logger.info(f"Initialized UltravoxSTTService with hosted model at: {api_url}")
        logger.info(f"Whisper transcription service at: {whisper_api_url}")
        if save_whisper_audio_for_testing:
            logger.info("✅ Whisper audio saving is ENABLED (files will be saved to whisper_output/)")
        else:
            logger.info("❌ Whisper audio saving is DISABLED")
        if tools:
            try:
                logger.info(f"Configured with {len(tools)} tools: {[t['function']['name'] for t in tools]}")
            except Exception:
                logger.info("Configured with tools")
    
    async def _warm_up_model(self):
        logger.info("Checking hosted Ultravox model connection...")
        try:
            async with aiohttp.ClientSession() as session:
                async with session.head(self._model.api_url, timeout=5) as response:
                    logger.info(f"Hosted model API endpoint is reachable (HTTP {response.status})")
        except Exception as e:
            logger.warning(f"Could not reach hosted model API: {e}")
        
        logger.info("Checking Whisper model connection...")
        try:
            async with aiohttp.ClientSession() as session:
                async with session.head(self._whisper_service.api_url, timeout=5) as response:
                    logger.info(f"Whisper API endpoint is reachable (HTTP {response.status})")
        except Exception as e:
            logger.warning(f"Could not reach Whisper API: {e}")
        
        logger.info("Model connection check completed")
    
    def can_generate_metrics(self) -> bool:
        return True
    
    async def start(self, frame: StartFrame):
        await super().start(frame)
        self._connection_active = True
        # Seed chat history with system prompt if provided
        if self._system_prompt:
            self._chat_history = [{"role": "system", "content": self._system_prompt}]
        else:
            self._chat_history = []
        await self._warm_up_model()
        logger.info("UltravoxSTTService started")
    
    async def stop(self, frame: EndFrame):
        await super().stop(frame)
        self._connection_active = False
        self._chat_history = []
        logger.info("UltravoxSTTService stopped")
    
    async def cancel(self, frame: CancelFrame):
        await super().cancel(frame)
        self._connection_active = False
        self._buffer = AudioBuffer()
        self._chat_history = []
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
        """Process collected audio frames with hosted Ultravox and handle tool-calls.
        Uses Whisper for transcription to reduce token usage in chat history."""
        try:
            self._buffer.is_processing = True
            
            if not self._buffer.frames:
                logger.warning("No audio frames to process")
                yield ErrorFrame("No audio frames to process")
                return
            
            # Collect audio numpy arrays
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
            
            # Yield transcription frame using Whisper (for display)
            logger.info("Transcribing audio with Whisper...")
            whisper_transcription = await self._whisper_service.transcribe_audio(audio_data)
            
            if whisper_transcription:
                logger.info(f"Whisper transcription: {whisper_transcription}")
                # Emit transcription frame for LiveKit/RTVI display
                # Convert timestamp to string as required by RTVI
                current_timestamp = str(time.time())
                transcription_frame = TranscriptionFrame(
                    user_id="user",
                    timestamp=current_timestamp,  # MUST be string
                    text=whisper_transcription
                )
                yield transcription_frame
            else:
                logger.warning("Whisper transcription returned empty or failed")
            
            yield LLMFullResponseStartFrame()
            
            # Variables for tracking response
            transcript_accum = ""
            response_received = False
            
            # Variables to collect tool_calls
            pending_tool_calls = {}  # id -> {function: {name, arguments}}
            
            # Variables to collect function_call (OLD FORMAT)
            function_call_name = None
            function_call_args_fragments = []
            
            # Primary streaming: send audio to Ultravox model
            # Use only previous chat history (without current audio) for context
            async for response in self._model.generate(
                audio=audio_data,
                temperature=self._temperature,
                max_tokens=self._max_tokens,
                tools=self._tools,
                tool_choice=self._tool_choice,
                conversation_messages=self._chat_history,  # Previous history only
            ):
                response_received = True
                # Ensure TTFB metrics only stop on first chunk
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
                    
                    # Content excerpts (normal text streaming)
                    if "content" in delta and delta["content"]:
                        new_text = delta["content"]
                        transcript_accum += new_text
                        logger.info(f"Received text from model: {new_text}")
                        yield LLMTextFrame(text=new_text)
                    
                    # NEW FORMAT: tool_calls (OpenAI style)
                    if "tool_calls" in delta and delta["tool_calls"]:
                        logger.debug(f"Processing tool_calls delta: {delta['tool_calls']}")
                        for tool_call_delta in delta["tool_calls"]:
                            tool_call_id = tool_call_delta.get("id")
                            index = tool_call_delta.get("index", 0)
                            
                            key = f"tool_{index}"
                            if key not in pending_tool_calls:
                                pending_tool_calls[key] = {
                                    "id": tool_call_id or f"tool_{index}",
                                    "type": "function",
                                    "function": {"name": "", "arguments": ""}
                                }
                            
                            # Update ID if we get one later
                            if tool_call_id and pending_tool_calls[key]["id"].startswith("tool_"):
                                pending_tool_calls[key]["id"] = tool_call_id
                            
                            if "function" in tool_call_delta:
                                func_delta = tool_call_delta["function"]
                                if "name" in func_delta:
                                    pending_tool_calls[key]["function"]["name"] = func_delta["name"]
                                    logger.info(f"Model requested tool: {func_delta['name']}")
                                if "arguments" in func_delta:
                                    old_args = pending_tool_calls[key]["function"]["arguments"]
                                    pending_tool_calls[key]["function"]["arguments"] += func_delta["arguments"]
                    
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
            
            # ✅ Add user transcription (from Whisper) to chat history
            if whisper_transcription:
                self._chat_history.append({"role": "user", "content": whisper_transcription})
                logger.info(f"✅ Added user transcription to chat history: {whisper_transcription[:50]}...")
            
            # ✅ Add initial assistant response to history
            if transcript_accum.strip():
                self._chat_history.append({"role": "assistant", "content": transcript_accum})
                logger.info(f"✅ Added initial assistant response to history: {transcript_accum[:50]}...")
            
            # Handle tool calls (NEW FORMAT)
            if pending_tool_calls and self._tool_dispatcher:
                logger.info(f"Processing {len(pending_tool_calls)} tool calls")
                
                # Collect tool messages to append
                for tool_call_id, tool_call in pending_tool_calls.items():
                    function_name = tool_call["function"]["name"]
                    raw_args = tool_call["function"]["arguments"]
                    
                    logger.info(f"Raw arguments received: '{raw_args}'")
                    
                    # Parse arguments
                    parsed_args = {}
                    if raw_args.strip():
                        try:
                            parsed_args = json.loads(raw_args)
                            logger.info(f"Successfully parsed JSON: {parsed_args}")
                        except json.JSONDecodeError as e:
                            logger.warning(f"Failed to parse JSON directly: {e}")
                            try:
                                start_brace = raw_args.find('{')
                                end_brace = raw_args.rfind('}')
                                if start_brace != -1 and end_brace != -1 and end_brace > start_brace:
                                    json_candidate = raw_args[start_brace:end_brace + 1]
                                    logger.info(f"Extracted JSON candidate: '{json_candidate}'")
                                    parsed_args = json.loads(json_candidate)
                                    logger.info(f"Successfully parsed extracted JSON: {parsed_args}")
                                else:
                                    logger.info("No complete JSON found, treating as raw text")
                                    parsed_args = {"query": raw_args.strip('"')}
                            except Exception as e2:
                                logger.error(f"All JSON parsing attempts failed: {e2}")
                                import re
                                matches = re.findall(r'"([^\"]*)"', raw_args)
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
                    
                    # Append tool result to chat history as a tool message
                    tool_message = {"role": "tool", "name": function_name, "content": tool_result_str}
                    self._chat_history.append(tool_message)
                    logger.info(f"✅ Added tool result to history for function: {function_name}")
                
                # Now ask the model to produce a final assistant response using the full history
                followup_transcript = ""
                async for response in self._model.generate(
                    text="Please provide a helpful response based on the conversation and tool results.",
                    temperature=self._temperature,
                    max_tokens=self._max_tokens,
                    conversation_messages=list(self._chat_history),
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
                            followup_transcript += new_text
                            yield LLMTextFrame(text=new_text)
                
                # Append assistant follow-up into history
                if followup_transcript.strip():
                    self._chat_history.append({"role": "assistant", "content": followup_transcript})
                    logger.info(f"✅ Added final assistant response to history: {followup_transcript[:50]}...")
            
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
                
                # Append tool message to history
                self._chat_history.append({"role": "tool", "name": function_call_name, "content": tool_result_str})
                logger.info(f"✅ Added tool result to history for function: {function_call_name}")
                
                # Get final response
                followup_transcript = ""
                async for response in self._model.generate(
                    text="Based on the tool results provided, give a helpful response.",
                    temperature=self._temperature,
                    max_tokens=self._max_tokens,
                    conversation_messages=list(self._chat_history),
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
                            followup_transcript += new_text
                            yield LLMTextFrame(text=new_text)
                
                if followup_transcript.strip():
                    self._chat_history.append({"role": "assistant", "content": followup_transcript})
                    logger.info(f"✅ Added final assistant response to history: {followup_transcript[:50]}...")
            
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