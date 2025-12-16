# #
# # Copyright (c) 2025, Daily
# #
# # SPDX-License-Identifier: BSD 2-Clause License
# #
# import asyncio
# import os
# from contextlib import asynccontextmanager
# from typing import Any, Dict

# import uvicorn
# from dotenv import load_dotenv
# from fastapi import FastAPI, Request, WebSocket
# from fastapi.middleware.cors import CORSMiddleware

# # Load environment variables
# load_dotenv(override=True)

# from bot_fast_api import run_bot
# from bot_websocket_server import run_bot_websocket_server


# @asynccontextmanager
# async def lifespan(app: FastAPI):
#     """Handles FastAPI startup and shutdown."""
#     yield  # Run app


# # Initialize FastAPI app with lifespan manager
# app = FastAPI(lifespan=lifespan)

# # Configure CORS to allow requests from any origin
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )


# @app.websocket("/ws")
# async def websocket_endpoint(websocket: WebSocket):
#     await websocket.accept()
#     print("WebSocket connection accepted")
#     try:
#         await run_bot(websocket)
#     except Exception as e:
#         print(f"Exception in run_bot: {e}")


# @app.post("/connect")
# async def bot_connect(request: Request) -> Dict[Any, Any]:
#     server_mode = os.getenv("WEBSOCKET_SERVER", "fast_api")
#     if server_mode == "websocket_server":
#         ws_url = "ws://localhost:8765"
#     else:
#         ws_url = "ws://localhost:7860/ws"
#     return {"ws_url": ws_url}


# async def main():
#     server_mode = os.getenv("WEBSOCKET_SERVER", "fast_api")
#     tasks = []
#     try:
#         if server_mode == "websocket_server":
#             tasks.append(run_bot_websocket_server())

#         config = uvicorn.Config(app, host="0.0.0.0", port=7860)
#         server = uvicorn.Server(config)
#         tasks.append(server.serve())

#         await asyncio.gather(*tasks)
#     except asyncio.CancelledError:
#         print("Tasks cancelled (probably due to shutdown).")


# if __name__ == "__main__":
#     asyncio.run(main())


# ws://ozark.icu:7860/ws
# ws://pipecat.ozark.icu:7860/ws
# http://13.234.249.67:7860


#  curl -X POST http://pipecat.ozark.icu:7860/connect






################. Experimental Below.################



# # Copyright (c) 2025, Daily

# # SPDX-License-Identifier: BSD 2-Clause License
# # #

# import base64
# import json

# import asyncio
# import os
# from contextlib import asynccontextmanager
# from typing import Any, Dict

# import uvicorn
# from dotenv import load_dotenv
# from fastapi import FastAPI, Request, WebSocket
# from fastapi.middleware.cors import CORSMiddleware

# # Load environment variables
# load_dotenv(override=True)

# from bot_fast_api import run_bot
# from bot_websocket_server import run_bot_websocket_server


# @asynccontextmanager
# async def lifespan(app: FastAPI):
#     """Handles FastAPI startup and shutdown."""
#     yield  # Run app


# # Initialize FastAPI app with lifespan manager
# app = FastAPI(lifespan=lifespan)

# # Configure CORS to allow requests from any origin
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )


# @app.websocket("/ws")
# async def websocket_endpoint(websocket: WebSocket):
#     await websocket.accept()
#     print("WebSocket connection accepted")
#     try:
#         await run_bot(websocket)
#     except Exception as e:
#         print(f"Exception in run_bot: {e}")


# @app.post("/connect")
# async def bot_connect(request: Request) -> Dict[Any, Any]:
#     server_mode = os.getenv("WEBSOCKET_SERVER", "fast_api")
#     if server_mode == "websocket_server":
#         ws_url = "ws://localhost:8765"
#     else:
#         ws_url = "ws://localhost:7860/ws"
#     return {"ws_url": ws_url}


# ### NEW: Simple WebSocket endpoint for media bridges ###

# # @app.websocket("/ws_raw")
# # async def websocket_raw_bridge(websocket: WebSocket):
# #     """
# #     Simple WebSocket endpoint for media bridges.
# #     Expects JSON text messages with these events:
# #       {"event":"start", "sample_rate":16000}
# #       {"event":"media", "payload":"<base64-pcm-bytes>"}
# #       {"event":"stop"}

# #     On each "media" event it decodes base64 PCM and calls `process_audio_and_get_tts_response`.
# #     The handler returns TTS audio in messages:
# #       {"event":"media_out", "payload":"<base64-pcm-bytes>"}

# #     NOTE: `process_audio_and_get_tts_response` is a placeholder and must be replaced
# #     with your actual integration (Pipecat pipeline / STT->LLM->TTS).
# #     """
# #     await websocket.accept()
# #     print("Bridge connected to /ws_raw:", websocket.client)
# #     sample_rate = 16000

# #     async def process_audio_and_get_tts_response(pcm_bytes: bytes, sample_rate: int):
# #         """
# #         Placeholder processing function.
# #         Right now it simply *echos* the incoming audio back (for testing).
# #         Replace this with real STT->LLM->TTS or a call into your Pipecat pipeline.
# #         It must return (tts_pcm_bytes, sample_rate).
# #         """
# #         # Very small simulated latency to mimic processing
# #         await asyncio.sleep(0.03)
# #         return pcm_bytes, sample_rate

# #     try:
# #         async for text in websocket.iter_text():
# #             try:
# #                 msg = json.loads(text)
# #             except Exception as e:
# #                 # ignore malformed messages
# #                 print("Malformed JSON from bridge:", e)
# #                 continue

# #             ev = msg.get("event", "")
# #             if ev == "start":
# #                 sample_rate = int(msg.get("sample_rate", sample_rate))
# #                 print(f"Bridge stream START sample_rate={sample_rate}")

# #             elif ev == "media":
# #                 payload_b64 = msg.get("payload")
# #                 if not payload_b64:
# #                     continue
# #                 try:
# #                     pcm_bytes = base64.b64decode(payload_b64)
# #                 except Exception as e:
# #                     print("Failed to base64-decode media payload:", e)
# #                     continue

# #                 # Call processing function (replace with your pipeline integration)
# #                 try:
# #                     tts_pcm, out_sr = await process_audio_and_get_tts_response(pcm_bytes, sample_rate)
# #                 except Exception as e:
# #                     print("Error while processing audio:", e)
# #                     # You may want to send an error message back; for now continue
# #                     continue

# #                 # send back TTS audio as base64
# #                 out_b64 = base64.b64encode(tts_pcm).decode("ascii")
# #                 resp = {"event": "media_out", "payload": out_b64}
# #                 await websocket.send_text(json.dumps(resp))

# #             elif ev == "stop":
# #                 print("Bridge stream STOP received")
# #                 break

# #             else:
# #                 # unknown event — ignore or log
# #                 print("Unknown event from bridge:", ev)

# #     except WebSocketDisconnect:
# #         print("Bridge disconnected /ws_raw")
# #     except Exception as e:
# #         print("Exception in /ws_raw handler:", e)
# #     finally:
# #         try:
# #             await websocket.close()
# #         except Exception:
# #             pass
# #         print("Closed /ws_raw")

# async def main():
#     server_mode = os.getenv("WEBSOCKET_SERVER", "fast_api")
#     tasks = []
#     try:
#         if server_mode == "websocket_server":
#             tasks.append(run_bot_websocket_server())

#         config = uvicorn.Config(app, host="0.0.0.0", port=7860)
#         server = uvicorn.Server(config)
#         tasks.append(server.serve())

#         await asyncio.gather(*tasks)
#     except asyncio.CancelledError:
#         print("Tasks cancelled (probably due to shutdown).")


# if __name__ == "__main__":
#     asyncio.run(main())


# # # ws://ozark.icu:7860/ws
# # # ws://pipecat.ozark.icu:7860/ws
# # # http://13.234.249.67:7860


# # #  curl -X POST http://pipecat.ozark.icu:7860/connect


