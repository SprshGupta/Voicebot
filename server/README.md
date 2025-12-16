# pipecat-websocket-bot
### Development Mode
```bash
uvicorn src.audioconnector.main:app --reload
```

### Production Mode
```bash
uvicorn src.audioconnector.main:app --host 0.0.0.0 --port 8080