# Voicebot: Pipecat WebSocket Voice Agent + Genesys AudioHook Bridge

A real-time, Hindi/English (Hinglish) **customer-support voice bot** built on Pipecat. Audio arrives over WebSockets, either from a browser client or from a **Genesys Cloud AudioHook** contact-center call. The bot runs a self-hosted Ultravox speech-LLM with tool calling and replies through Azure neural TTS.

![Python](https://img.shields.io/badge/python-3.10-3776AB?logo=python&logoColor=white) ![Pipecat](https://img.shields.io/badge/Pipecat-0.0.8x-6c47ff) ![FastAPI](https://img.shields.io/badge/FastAPI-WebSocket-009688?logo=fastapi&logoColor=white) ![TypeScript](https://img.shields.io/badge/client-TypeScript%20%2B%20Vite-3178C6?logo=typescript&logoColor=white)

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Tech Stack](#tech-stack)
- [Architecture](#architecture)
- [Directory Structure](#directory-structure)
- [File Reference](#file-reference)
- [Getting Started](#getting-started)
- [How to Run](#how-to-run)
- [API Reference](#api-reference)
- [Configuration](#configuration)
- [Troubleshooting / Notes](#troubleshooting--notes)
- [Credits](#credits)

---

## Overview

The project has two halves:

| Part | What it does |
|---|---|
| **`server/`** (Python) | A FastAPI app that hosts the **Pipecat voice pipeline** at `/ws`. It also hosts a **Genesys AudioHook bridge** at `/intelliconverse/Call.Ani`, which accepts a contact-center audio stream and relays it to the pipeline. |
| **`client/`** (TypeScript) | A minimal browser client built with the Pipecat JS SDK and WebSocket transport. It captures the microphone and plays the bot's voice, for local testing. |

The bot is an **airline customer-support assistant**. It speaks Hinglish, collects details conversationally with read-back confirmation, and calls three tools: **flight/PNR status, FAQ lookup and flight search**.

## Key Features

- **Speech-LLM pipeline (no separate STT step).** A custom `UltravoxSTTService` plugin sends user audio straight to a **self-hosted Ultravox** endpoint, which understands speech and generates the reply with **function calling**. An optional Whisper transcription URL is used for logging and testing.
- **Azure neural TTS** at 8 kHz, which suits telephony.
- **Low-latency turn-taking:**
  - Silero VAD, with tuned confidence and start/stop timings
  - Pipecat **Smart Turn v3**, a local end-of-turn model
  - `noisereduce` input filtering
  - an optional **DeepFilterNet** filter (`plugins/audio/filters/`)
- **Tool calling** through `tools/definitions.py` and `tools/handlers.py`, plus an inline dispatcher in `bot_fast_api.py`:
  - `get_flight_status(pnr, surname)`
  - `faq_lookup(question)`
  - `search_flights(source, destination, date, time)`
- **Detailed voice system prompt.** It covers intent gating, read-back confirmation with two attempts, a WhatsApp fallback, date normalisation (`{TODAY_DATE}`) and number/currency speaking rules.
- **Genesys AudioHook bridge** (`audioconnector/`). It implements the AudioHook protocol:
  - open, close, ping, DTMF, playback and error handlers
  - signature verification
  - audio buffering and resampling between 8 kHz Genesys audio and 16 kHz Pipecat audio
  - reconnect with backoff
- **RTVI protocol** support, so the Pipecat JS client gets bot-ready, transcript and metrics events.
- **One isolated pipeline per WebSocket connection.**

## Tech Stack

| Layer | Technology |
|---|---|
| Voice pipeline | Pipecat (`pipecat-ai[google,silero,websocket]`) |
| Speech-LLM | Ultravox (self-hosted, OpenAI-compatible endpoint) via custom plugin |
| TTS | Azure Cognitive Services Speech (`AzureTTSService`) |
| VAD / turn detection | Silero VAD, Pipecat Smart Turn v3 |
| Noise suppression | noisereduce, DeepFilterNet (optional) |
| Server | FastAPI, Uvicorn, WebSockets, Protobuf frame serializer |
| Contact-center | Genesys Cloud AudioHook (custom `audioconnector` package) |
| Client | TypeScript, Vite 6, `@pipecat-ai/client-js`, `@pipecat-ai/websocket-transport` |
| Tunnel (dev) | ngrok |

## Architecture

```mermaid
flowchart LR
    subgraph Clients
        B["Browser client<br/>client/ (Vite)"]
        G["Genesys Cloud<br/>AudioHook"]
    end

    B -- "POST /connect → ws_url" --> S
    B -- "WS /ws (protobuf frames)" --> S
    G -- "WS /intelliconverse/Call.Ani" --> AC["audioconnector<br/>WebSocketServer"]
    AC -- "WS ws://…:7860/ws<br/>(PIPECAT_URL)" --> S

    subgraph S["server.py: FastAPI :7860"]
        direction TB
        T["FastAPIWebsocketTransport<br/>noisereduce · Silero VAD · Smart Turn v3"] --> R[RTVIProcessor]
        R --> U["UltravoxSTTService<br/>(speech → LLM + tools)"]
        U --> Z["AzureTTSService<br/>8 kHz"]
        Z --> T
    end

    U -- "tool calls" --> API["Flight status · FAQ · Flight search APIs"]
    U -- "HTTP" --> UV["Self-hosted Ultravox<br/>(+ Whisper transcribe)"]
```

**Per-connection flow (`run_bot` in `server/bot_fast_api.py`):**

1. The transport receives protobuf audio frames. It applies noise reduction, then VAD, then Smart Turn end-of-utterance detection.
2. The `UltravoxSTTService` sends the user's audio and the system prompt to Ultravox. Ultravox streams text back and may call tools; `tool_dispatcher` runs the HTTP calls and returns the results to the model.
3. The text goes to Azure TTS, and the audio is sent back over the same WebSocket.
4. When the client connects, the bot plays a Hindi greeting. When the client disconnects, the task is cancelled.

## Directory Structure

```text
.
├── README.md
├── ngrok.yml                         # ngrok tunnel config for exposing :7860 (contains an auth token, see Notes)
├── client/                           # Browser test client
│   ├── index.html                    # UI shell (connect / disconnect, logs)
│   ├── src/app.ts                    # ▶ Pipecat JS client: mic capture, WebSocket transport, RTVI events
│   ├── src/style.css
│   ├── src/test-client.js            # Node WebSocket smoke test (`npm test`)
│   ├── package.json                  # Scripts: dev / build / preview / test
│   ├── vite.config.js, tsconfig*.json
│   └── README.md                     # Client setup notes
└── server/
    ├── server.py                     # ▶ FastAPI entry point (:7860): /health, /connect, /ws, Genesys WS endpoint
    ├── bot_fast_api.py               # run_bot(): Pipecat pipeline, system prompt, tool schemas + dispatcher
    ├── bot_websocket_server.py       # Alternative pipeline using Pipecat's standalone WebSocket server (:8765)
    ├── azure_tts_whisper_df.py       # Experimental pipeline variant (Azure TTS + Whisper + DeepFilterNet)
    ├── audioconnector/               # Genesys AudioHook ↔ Pipecat bridge
    │   ├── config.py                 #   Pydantic config from env (Pipecat URL, Genesys audio format, buffers, server)
    │   ├── websocket/server.py       #   WebSocketServer: AudioHook session handling
    │   ├── websocket/message_handlers/  # open / close / ping / dtmf / playback / error handlers + registry
    │   ├── protocol/                 #   AudioHook message models (Python + reference TS)
    │   ├── auth/                     #   HTTP signature verification for AudioHook
    │   ├── services/                 #   ASR / TTS / DTMF / bot / pipecat client services, secrets
    │   └── common/                   #   Session state, env helpers
    ├── plugins/                      # Custom Pipecat services
    │   ├── ultravox/stt.py           #   UltravoxSTTService (speech-LLM + tool calling)  ← used
    │   ├── ultravox/*_stt.py         #   Earlier variants (audio-only, Whisper-first, no chat context)
    │   ├── sarvam/tts.py             #   Sarvam TTS service (alternative TTS)
    │   └── audio/filters/            #   DeepFilterNet noise-suppression filters
    ├── tools/
    │   ├── definitions.py            #   Tool JSON schemas
    │   └── handlers.py               #   Tool HTTP handlers
    ├── pipecatt/                     # Vendored snapshot of Pipecat source (reference; runtime uses `pipecat` pip package)
    ├── orignal_files/                # Original Pipecat websocket example files (reference)
    ├── rough_files/                  # Experiments (custom servers, PJSUA/Asterisk SIP bridge prototype)
    ├── requirements.txt              # Main dependency list
    ├── requirements_2.txt, requirements_3.txt   # Alternative/pinned dependency snapshots
    ├── env.example                   # Minimal env template
    ├── notes.txt                     # Asterisk / PJSIP setup notes
    └── README.md                     # Old server notes
```

## File Reference

| File | Purpose | How / when to run |
|---|---|---|
| ▶ `server/server.py` | Main FastAPI server, hosting the browser WebSocket and the Genesys bridge | `cd server && python server.py` (listens on `SERVER_HOST:SERVER_PORT`, default `0.0.0.0:7860`) |
| `server/bot_fast_api.py` | Builds and runs the per-connection Pipecat pipeline | Imported by `server.py` (`run_bot`) |
| `server/bot_websocket_server.py` | Standalone WebSocket-server mode on `:8765` | Set `WEBSOCKET_SERVER=websocket_server` and enable it in `server.py` (currently commented out) |
| `server/azure_tts_whisper_df.py` | Experimental pipeline variant | `python azure_tts_whisper_df.py` (experiment) |
| `server/audioconnector/` | Genesys AudioHook implementation | Used through `/intelliconverse/Call.Ani` |
| ▶ `client/src/app.ts` | Browser client | `cd client && npm run dev` → <http://localhost:5173> |
| `client/src/test-client.js` | Node smoke test against the server | `cd client && npm test` |
| `ngrok.yml` | Public tunnel for Genesys or remote testing | `ngrok start --config ngrok.yml voicebot` |
| `server/notes.txt` | Asterisk/PJSIP notes for SIP experiments | Reference only |

## Getting Started

### Prerequisites

- **Python 3.10+** and **Node.js 18+**
- A reachable **self-hosted Ultravox** endpoint (OpenAI-compatible) and, optionally, a Whisper transcription endpoint
- An **Azure Speech** resource (key + region)
- A Hugging Face token, if the Smart Turn or Silero model downloads need one
- ngrok, for exposing the server to Genesys

### Server setup

```bash
git clone https://github.com/SprshGupta/Voicebot.git
cd Voicebot/server

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

cp env.example .env
```

### Environment variables

| Variable | Required | Description |
|---|---|---|
| `AZURE_SPEECH_API_KEY` | ✅ | Azure Speech key for TTS |
| `AZURE_SPEECH_REGION` | ✅ | Azure Speech region |
| `voice` | ✅ | Azure neural voice name (e.g. a Hindi or English neural voice) |
| `HF_TOKEN` | ✅ (checked at startup) | Hugging Face token |
| `WEBSOCKET_SERVER` | optional | `fast_api` (default) or `websocket_server`; sets the URL returned by `/connect` |
| `SERVER_HOST` / `SERVER_PORT` | optional | Bind address (default `0.0.0.0:7860`) |
| `PIPECAT_URL` | optional | Where the Genesys bridge connects (default `ws://localhost:7860/ws`) |
| `PIPECAT_SAMPLE_RATE`, `GENESYS_SAMPLE_RATE`, `GENESYS_CHANNELS`, … | optional | Audio format and buffering for the bridge (see `audioconnector/config.py`) |
| `LOG_LEVEL`, `ENVIRONMENT`, `DEBUG` | optional | Logging and environment |
| `GOOGLE_API_KEY` | optional | Listed in `env.example`, for the Google/Gemini services |

> The Ultravox and Whisper endpoint URLs are **hard-coded** in `run_bot()` (`api_url`, `transcribe_url`). Change them to your own endpoints.

### Client setup

```bash
cd client
npm install
```

## How to Run

**1. Start the server** (run this first):

```bash
cd server
python server.py              # → http://0.0.0.0:7860  (health: /health)
```

**2. Open the browser client:**

```bash
cd client
npm run dev                   # → http://localhost:5173, click Connect and speak
```

**3. Expose the server to Genesys (optional):**

```bash
ngrok start --config ngrok.yml voicebot
# Genesys AudioHook URI: wss://<your-ngrok-domain>/intelliconverse/Call.Ani
```

**4. Run the client smoke test:**

```bash
cd client && npm test
```

**5. Build the client for production:**

```bash
cd client && npm run build && npm run preview
```

## API Reference

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | `{status, environment, server:{host,port}}` |
| `POST` | `/connect` | Returns `{ "ws_url": "ws://<host>:<port>/ws" }` for the Pipecat client |
| `WS` | `/ws` | Pipecat protobuf WebSocket; one bot pipeline per connection |
| `WS` | `/intelliconverse/Call.Ani` | Genesys AudioHook endpoint, bridged to `/ws` |

**Example:**

```bash
curl http://localhost:7860/health
curl -X POST http://localhost:7860/connect
```

## Configuration

| Where | What |
|---|---|
| `server/.env` | Keys and server/bridge settings |
| `bot_fast_api.py` → `system_prompt` | Persona, language rules, tool-calling policy |
| `bot_fast_api.py` → `tools`, `tool_dispatcher` | Tool schemas and the HTTP calls behind them |
| `bot_fast_api.py` → `VADParams`, `SmartTurnParams` | Turn-taking sensitivity |
| `bot_fast_api.py` → `UltravoxSTTService(...)` | Endpoint, temperature, max tokens, streaming, minimum audio length |
| `audioconnector/config.py` | All bridge settings, with defaults |

## Troubleshooting / Notes

- **⚠️ `ngrok.yml` contains an ngrok auth token.** Rotate it in the ngrok dashboard and replace it with a placeholder.
- **Hard-coded endpoints.** The Ultravox and Whisper URLs, and the tool API URLs, are written into `bot_fast_api.py`.
- **`server/README.md` is outdated.** It references `src.audioconnector.main`, which doesn't exist. Use `python server.py`.
- **Stray files.** `server/=0.0.82` and `server/=0.0.86` are pip output captured by a mistyped `pip install pipecat-ai>=0.0.8x`. They can be deleted.
- **Vendored Pipecat.** `server/pipecatt/` is a reference snapshot. Imports use the installed `pipecat` package.
- **Committed build output.** `client/.vite/` and `client/dist/` are build artifacts; the `.gitignore` now excludes them.
- **8 kHz TTS output** is tuned for telephony. Raise `sample_rate` for browser-only use.

## Credits

- [Pipecat](https://github.com/pipecat-ai/pipecat) and its WebSocket example (BSD-2-Clause, © Daily), which this project started from.
- [Ultravox](https://github.com/fixie-ai/ultravox) speech-LLM.
- [Genesys AudioHook protocol](https://developer.genesys.cloud/devapps/audiohook/).
