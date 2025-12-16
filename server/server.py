

#########


#
# Copyright (c) 2025, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#
import asyncio
import logging
import os
from contextlib import asynccontextmanager
from typing import Any, Dict

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, Request, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from audioconnector.websocket.server import WebSocketServer
from audioconnector.config import get_config

# Load environment variables
load_dotenv(override=True)

# Initialize logger
logger = logging.getLogger(__name__)

from bot_fast_api import run_bot
# from bot_websocket_server import run_bot_websocket_server


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handles FastAPI startup and shutdown."""
    logger.info("Starting Genesys-Pipecat bridge server...")
    config = get_config()
    logger.info(f"Environment: {config.environment}")
    logger.info(f"Server: {config.server.host}:{config.server.port}")
    
    yield  # Run app
    
    logger.info("Shutting down server...")


# Initialize FastAPI app with lifespan manager
app = FastAPI(
    title="Genesys-Pipecat Bridge",
    description="WebSocket bridge between Genesys AudioHook and Pipecat",
    version="1.0.0",
    lifespan=lifespan
)

# Configure CORS to allow requests from any origin
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health_check() -> Dict[str, Any]:
    """Health check endpoint"""
    config = get_config()
    return {
        "status": "healthy",
        "environment": config.environment,
        "server": {
            "host": config.server.host,
            "port": config.server.port
        }
    }


@app.post("/connect")
async def bot_connect(request: Request) -> Dict[Any, Any]:
    """Get WebSocket connection URL"""
    config = get_config()
    server_mode = os.getenv("WEBSOCKET_SERVER", "fast_api")
    
    if server_mode == "websocket_server":
        ws_url = "ws://localhost:8765"
    else:
        ws_url = f"ws://{config.server.host}:{config.server.port}/ws"
    
    return {"ws_url": ws_url}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """
    WebSocket endpoint for Pipecat client connections
    
    Args:
        websocket: Incoming WebSocket connection
    """
    await websocket.accept()
    logger.info("WebSocket connection accepted")
    try:
        await run_bot(websocket)
    except Exception as e:
        logger.error(f"Exception in run_bot: {e}", exc_info=True)


# @app.websocket("/intelliconverse/tel:{phone_number}")
@app.websocket("/intelliconverse/Call.Ani")
# async def genesys_websocket_endpoint(websocket: WebSocket, phone_number: str):
async def genesys_websocket_endpoint(websocket: WebSocket):
    """
    WebSocket endpoint for Genesys AudioHook connections
    
    Args:
        websocket: Incoming WebSocket connection
        phone_number: Phone number from URL path
    """
    # logger.info(f"Genesys WebSocket connection initiated for phone number: {phone_number}")
    logger.info(f"Genesys WebSocket connection initiated for phone number: ")
    ws_server = WebSocketServer()
    await ws_server.handle_websocket(websocket)


async def main():
    """Main entry point"""
    config = get_config()
    server_mode = os.getenv("WEBSOCKET_SERVER", "fast_api")
    tasks = []
    
    try:
        # Uncomment if using separate WebSocket server mode
        # if server_mode == "websocket_server":
        #     tasks.append(run_bot_websocket_server())

        uvicorn_config = uvicorn.Config(
            app,
            host=config.server.host,
            port=config.server.port,
            log_level=config.logging.level.lower()
        )
        server = uvicorn.Server(uvicorn_config)
        tasks.append(server.serve())

        await asyncio.gather(*tasks)
    except asyncio.CancelledError:
        logger.info("Tasks cancelled (probably due to shutdown).")
    except Exception as e:
        logger.error(f"Server error: {e}", exc_info=True)


if __name__ == "__main__":
    asyncio.run(main())



# #######ngrok http --domain=pseudoorganic-skylar-hedgehoggy.ngrok-free.dev 7860