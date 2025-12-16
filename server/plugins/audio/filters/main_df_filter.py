# # df_filter.py — FINAL STABLE VERSION 🚀
# # DeepFilterNet + AGC + RMS debug + correct buffering (no passthrough leakage)

# import asyncio
# import numpy as np
# from loguru import logger
# import torch
# import samplerate
# from typing import Optional, List
# from df.enhance import init_df, enhance
# import time
# from pipecat.audio.filters.base_audio_filter import BaseAudioFilter

# TARGET_SR = 16000          # DFN required sample rate
# DFN_BLOCK = 512            # DFN block size (samples at 16k)

# log = logger


# def compute_rms(block_f32: np.ndarray) -> float:
#     """Return RMS energy of a PCM block [-1, 1]."""
#     if block_f32.size == 0:
#         return 0.0
#     return float(np.sqrt(np.mean(block_f32 ** 2)))


# def apply_agc(block: np.ndarray, target_rms=0.04, max_gain_db=12):
#     """
#     Normalize per block while avoiding over-amplification.
#     target_rms = 0.04 → conversational volume
#     max_gain_db = +12dB limit
#     """
#     rms = compute_rms(block)
#     if rms < 1e-6:
#         return block
#     gain = target_rms / rms
#     gain = min(gain, 10 ** (max_gain_db / 20))  # cap at 12 dB
#     return block * gain


# class DeepFilterNetFilter(BaseAudioFilter):
#     """Real-time DeepFilterNet filter for Pipecat."""

#     def __init__(self, *, model_dir: str, device: Optional[str] = None):
#         self._model_dir = model_dir
#         self._device = device

#         self._model = None
#         self._df_state = None

#         self._sample_rate = 0
#         self._audio_buffer = bytearray()
#         self._ready = False

#     async def start(self, sample_rate: int):
#         self._sample_rate = sample_rate
#         loop = asyncio.get_running_loop()

#         def _init():
#             return init_df(self._model_dir) #, device=self._device)

#         try:
#             self._model, self._df_state, _, _ = await loop.run_in_executor(None, _init)
#             self._ready = True
#             log.info(f"🔊 DeepFilterNet initialized. Incoming SR={sample_rate}, DF SR={TARGET_SR}")
#         except Exception as e:
#             log.error(f"DeepFilterNet init failed: {e}")
#             self._ready = False

#     async def stop(self):
#         self._ready = False
#         self._audio_buffer.clear()

#     async def process_frame(self, frame: bytes) -> bytes:
#         return await self.filter(frame)

#     async def filter(self, audio: bytes) -> bytes:
#         if not self._ready:
#             return audio

#         # ---- Resample to 16k if needed ----
#         if self._sample_rate != TARGET_SR:
#             log.info("⚠ Resampling input → 16k for DeepFilterNet")
#             pcm = np.frombuffer(audio, dtype=np.int16).astype(np.float32) / 32768.0
#             pcm_16k = samplerate.resample(pcm, TARGET_SR / self._sample_rate, "sinc_best")
#             audio = (pcm_16k * 32768.0).astype(np.int16).tobytes()
#             self._sample_rate = TARGET_SR

#         # ---- Accumulate bytes ----
#         self._audio_buffer.extend(audio)
#         out_chunks: List[bytes] = []

#         loop = asyncio.get_running_loop()

#         # ---- Process full DF blocks ----
#         while len(self._audio_buffer) >= DFN_BLOCK * 2:
#             block = self._audio_buffer[: DFN_BLOCK * 2]
#             self._audio_buffer = self._audio_buffer[DFN_BLOCK * 2:]

#             block_f32 = np.frombuffer(block, dtype=np.int16).astype(np.float32) / 32768.0
#             rms_before = compute_rms(block_f32)
#             log.info(f" 🎙 DF Input RMS: {rms_before:.4f}")

#             # DF enhancement
#             def _process():
#                 try:
#                     x = torch.from_numpy(block_f32).float().unsqueeze(0)  # (1, N)
#                     time_s = time.time()
#                     out = enhance(self._model, self._df_state, x)
#                     tot_t = time.time() - time_s
#                     log.info(f"<<<<<<<<<<<<<<<<<<< time take to run enhance on one frame: {tot_t} >>>>>>>>>>>>>>>")
#                     out = out.detach().cpu().numpy().squeeze(0)
#                     return out
#                 except Exception as e:
#                     log.error(f"DeepFilterNet processing failed: {e}")
#                     return block_f32  # safe passthrough

#             block_out = await loop.run_in_executor(None, _process)

#             # 🔥 AGC — smooth consistent loudness
#             block_out = apply_agc(block_out)

#             rms_after = compute_rms(block_out)
#             log.info(f" ✨ DF Output RMS: {rms_after:.4f}")

#             out_i16 = np.clip(block_out * 32768.0, -32768, 32767).astype(np.int16)
#             out_chunks.append(out_i16.tobytes())

#         # ---- Output logic ----
#         if out_chunks:
#             log.info("⬅️ returning processed DF output block(s)")
#             return b"".join(out_chunks)

#         # NOT enough buffered audio for next DF block → HOLD (NO passthrough)
#         # Prevents leakage of raw unfiltered audio and volume drops
#         log.info("⏳ buffer < 1 block — holding for next frame (no passthrough)")
#         return b""

########


# # df_filter.py — FINAL STABLE VERSION 🚀
# # DeepFilterNet + AGC + RMS debug + correct buffering (no passthrough leakage)
 
import asyncio
import numpy as np
from loguru import logger
import torch
import samplerate
from typing import Optional, List
from df.enhance import init_df, enhance
import time
from pipecat.audio.filters.base_audio_filter import BaseAudioFilter
 
# TARGET_SR = 16000          # DFN required sample rate
# DFN_BLOCK = 512            # DFN block size (samples at 16k)
 
# 512 block at 16k → 512 * (48/16) = 1536 samples at 48k
 
TARGET_SR = 48000
DFN_BLOCK = 1536    # 1536 samples @ 48k per DF block
 
 
log = logger
 
 
def compute_rms(block_f32: np.ndarray) -> float:
    """Return RMS energy of a PCM block [-1, 1]."""
    if block_f32.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(block_f32 ** 2)))
 
 
def apply_agc(block: np.ndarray, target_rms=0.04, max_gain_db=12):
    """
    Normalize per block while avoiding over-amplification.
    target_rms = 0.04 → conversational volume
    max_gain_db = +12dB limit
    """
    rms = compute_rms(block)
    if rms < 1e-6:
        return block
    gain = target_rms / rms
    gain = min(gain, 10 ** (max_gain_db / 20))  # cap at 12 dB
    return block * gain
 
 
class DeepFilterNetFilter(BaseAudioFilter):
    """Real-time DeepFilterNet filter for Pipecat."""
 
    def __init__(self, *, model_dir: str, device: Optional[str] = None):
        self._model_dir = model_dir
        self._device = device
 
        self._model = None
        self._df_state = None
 
        self._sample_rate = 0
        self._audio_buffer = bytearray()
        self._ready = False
 
    async def start(self, sample_rate: int):
        self._sample_rate = sample_rate
        loop = asyncio.get_running_loop()
 
        def _init():
            return init_df(self._model_dir) #, device=self._device)
 
        try:
            self._model, self._df_state, _, _ = await loop.run_in_executor(None, _init)
            self._ready = True
            log.info(f"🔊 DeepFilterNet initialized. Incoming SR={sample_rate}, DF SR={TARGET_SR}")
        except Exception as e:
            log.error(f"DeepFilterNet init failed: {e}")
            self._ready = False
 
    async def stop(self):
        self._ready = False
        self._audio_buffer.clear()
 
    async def process_frame(self, frame: bytes) -> bytes:
        return await self.filter(frame)
 
    async def filter(self, audio: bytes) -> bytes:
        if not self._ready:
            return audio
        orig_audio = audio
        orig_sr = self._sample_rate
 
        # ---- Resample to 16k if needed ----
        if self._sample_rate != TARGET_SR:
            # log.info("⚠ Resampling input → 16k for DeepFilterNet")
            pcm = np.frombuffer(audio, dtype=np.int16).astype(np.float32) / 32768.0
            pcm_48k = samplerate.resample(pcm, TARGET_SR / self._sample_rate, "sinc_best")
            audio = (pcm_48k * 32768.0).astype(np.int16).tobytes()
            current_sr = TARGET_SR   # local: audio bytes are now at TARGET_SR
 
        # ---- Accumulate bytes ----
        self._audio_buffer.extend(audio)
        out_chunks: List[bytes] = []
 
        loop = asyncio.get_running_loop()
 
        # ---- Process full DF blocks ----
        while len(self._audio_buffer) >= DFN_BLOCK * 2:
            block = self._audio_buffer[: DFN_BLOCK * 2]
            self._audio_buffer = self._audio_buffer[DFN_BLOCK * 2:]
 
            block_f32 = np.frombuffer(block, dtype=np.int16).astype(np.float32) / 32768.0
            rms_before = compute_rms(block_f32)
            # log.info(f" 🎙 DF Input RMS: {rms_before:.4f}")
 
            # DF enhancement
            def _process():
                try:
                    x = torch.from_numpy(block_f32).float().unsqueeze(0)  # (1, N)
                    time_s = time.time()
                    out = enhance(self._model, self._df_state, x)
                    tot_t = time.time() - time_s
                    # log.info(f"<<<<<<<<<<<<<<<<<<< time take to run enhance on one frame: {tot_t} >>>>>>>>>>>>>>>")
                    out = out.detach().cpu().numpy().squeeze(0)
                    return out
                except Exception as e:
                    log.error(f"DeepFilterNet processing failed: {e}")
                    return block_f32  # safe passthrough
 
            block_out = await loop.run_in_executor(None, _process)
 
            # 🔥 AGC — smooth consistent loudness
            # block_out = apply_agc(block_out) ######### changed #########
 
            rms_after = compute_rms(block_out)
            # log.info(f" ✨ DF Output RMS: {rms_after:.4f}")
 
            out_i16 = np.clip(block_out * 32768.0, -32768, 32767).astype(np.int16)
            out_chunks.append(out_i16.tobytes())
 
        # ---- Output logic ----
        if out_chunks:
            audio_48 = b"".join(out_chunks)
 
            # convert 48k → 16k
            pcm = np.frombuffer(audio_48, dtype=np.int16).astype(np.float32) / 32768.0
            pcm_out = samplerate.resample(pcm, orig_sr / TARGET_SR, "sinc_fastest")
            return (pcm_out * 32768.0).astype(np.int16).tobytes()
 
        # NOT enough buffered audio for next DF block → HOLD (NO passthrough)
        # Prevents leakage of raw unfiltered audio and volume drops
        # log.info("⏳ buffer < 1 block — holding for next frame (no passthrough)")
        # return b""
        return orig_audio