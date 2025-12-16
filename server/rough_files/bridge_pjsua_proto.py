# bridge_pjsua_proto.py
import asyncio
import base64
import json
import os
import tempfile
import time
from loguru import logger

# pjsua imports may be like this depending on build:
try:
    import pjsua as pj
except Exception as e:
    print("pjsua import failed:", e)
    raise

import websockets

# CONFIG
ASTERISK_IP = "127.0.0.1"    # Asterisk server IP (or localhost)
PIPECAT_WS = "ws://127.0.0.1:7860/ws_raw"  # Pipecat raw websocket
SIP_USER = "pipecat-bridge"
SIP_PASS = "bridgepassword"
LOCAL_PORT = 5062

logger.remove()
logger.add(lambda m: print(m), level="INFO")

lib = None

class CallHandler(pj.CallCallback):
    def __init__(self, call, loop):
        pj.CallCallback.__init__(self, call)
        self.loop = loop
        self.recorder_id = None
        self.player_id = None
        self.ws = None
        self.running = True

    def on_state(self):
        logger.info("Call state: %s", self.call.info().state_text)
        if self.call.info().state == pj.CallState.CONFIRMED:
            # media up
            self.loop.create_task(self.media_loop())

    def on_media_state(self):
        logger.info("Media state: %s", self.call.info().media_state_text)

    async def media_loop(self):
        # Use pjsua's recorder API to write to temp file and read repeatedly
        tmpfile = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmpname = tmpfile.name
        tmpfile.close()
        # recorder
        rec_id = lib.create_recorder(tmpname)
        slot = lib.recorder_get_slot(rec_id)
        call_slot = self.call.info().conf_slot
        lib.conf_connect(call_slot, slot)
        logger.info("Recorder started: %s", tmpname)

        # Websocket to pipecat
        self.ws = await websockets.connect(PIPECAT_WS)
        await self.ws.send(json.dumps({"event": "start", "sample_rate": 16000}))

        try:
            # loop reading the file every 200ms
            last_size = 0
            while self.call.info().state == pj.CallState.CONFIRMED:
                await asyncio.sleep(0.2)
                try:
                    with open(tmpname, "rb") as f:
                        f.seek(last_size)
                        chunk = f.read()
                        if not chunk:
                            continue
                        last_size = f.tell()
                except Exception:
                    continue
                # send chunk as base64
                b64 = base64.b64encode(chunk).decode("ascii")
                msg = {"event": "media", "payload": b64}
                await self.ws.send(json.dumps(msg))
                # await a short reply (non-blocking)
                try:
                    reply = await asyncio.wait_for(self.ws.recv(), timeout=0.5)
                    r = json.loads(reply)
                    if r.get("event") == "media_out":
                        tts_b64 = r["payload"]
                        tts_bytes = base64.b64decode(tts_b64)
                        # write tts to temp file and play
                        tts_tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
                        tts_tmp.write(tts_bytes)
                        tts_tmp.flush()
                        tts_tmp.close()
                        player_id = lib.create_player(tts_tmp.name, loop=False)
                        player_slot = lib.player_get_slot(player_id)
                        lib.conf_connect(player_slot, call_slot)
                except asyncio.TimeoutError:
                    pass
        finally:
            try:
                await self.ws.send(json.dumps({"event":"stop"}))
                await self.ws.close()
            except:
                pass
            try:
                lib.recorder_destroy(rec_id)
            except:
                pass
            logger.info("media_loop exiting")

def log_cb(level, str, len):
    print(str)

def main():
    global lib
    loop = asyncio.get_event_loop()
    lib = pj.Lib()

    lib.init(log_cfg = pj.LogConfig(level=3, callback=log_cb))
    transport = lib.create_transport(pj.TransportType.UDP, pj.TransportConfig(LOCAL_PORT))
    lib.start()
    acc_cfg = pj.AccountConfig(domain=ASTERISK_IP, username=SIP_USER, password=SIP_PASS)
    acc = lib.create_account(acc_cfg)

    logger.info("PJSUA started, account created. Waiting for calls...")
    try:
        loop.run_forever()
    except KeyboardInterrupt:
        logger.info("KeyboardInterrupt")
    finally:
        lib.destroy()

if __name__ == "__main__":
    main()


######### uvicorn bridge_pjsua_proto:app --host 0.0.0.0 --port 7860
