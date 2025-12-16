#
# Copyright (c) 2024–2025, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""DeepFilterNet audio filter for Pipecat (16 kHz → 16 kHz).

This version assumes the DeepFilterNet model accepts 16 kHz audio
and outputs processed 16 kHz audio. It is structured like the
NoisereduceFilter — synchronous, minimal, and low latency.
"""

import numpy as np
import torch
from loguru import logger

from pipecat.audio.filters.base_audio_filter import BaseAudioFilter
from pipecat.frames.frames import FilterControlFrame, FilterEnableFrame

try:
    from df.enhance import init_df, enhance
except ModuleNotFoundError as e:
    logger.error(f"Exception: {e}")
    logger.error(
        "To use DeepFilterNet filtering, install: `pip install pipecat-ai[deepfilternet]`"
    )
    raise Exception(f"Missing module: {e}")


class DeepFilterNetFilter(BaseAudioFilter):
    """
    Synchronous DeepFilterNet audio filter.

    No background workers
    No resampling
    No block alignment
    Low CPU overhead
    Designed to drop into the Pipecat filter pipeline like NoisereduceFilter.
    """

    def __init__(self, *, model_dir: str, post_gain: float = 1.2):
        self._filtering = True
        self._sample_rate = 16000
        self._post_gain = post_gain

        logger.info("🔊 Initializing 16k→16k DeepFilterNet filter")

        try:
            self._model, self._df_state, suffix, epoch = init_df(
                model_dir,
                post_filter=True,
                log_level="ERROR",
            )
            logger.success(f"DeepFilterNet loaded: {suffix} (epoch={epoch})")
        except Exception as e:
            logger.error(f"Failed to load DFN model: {e}")
            raise

    async def start(self, sample_rate: int):
        """Called when transport starts"""
        self._sample_rate = sample_rate
        logger.info(f"DFN filter started @ {sample_rate} Hz")
        if sample_rate != 16000:
            logger.warning("⚠ DeepFilterNetFilter expects 16 kHz audio — unexpected rate passed in.")

    async def stop(self):
        """Cleanup hook — nothing needed"""
        pass

    async def process_frame(self, frame: FilterControlFrame):
        """Enable/disable filtering"""
        if isinstance(frame, FilterEnableFrame):
            self._filtering = frame.enable

    async def filter(self, audio: bytes) -> bytes:
        """Apply DeepFilterNet in 16k → 16k mode."""
        if not self._filtering or len(audio) == 0:
            return audio

        # Convert PCM16 to float32 in [-1, 1]
        pcm = np.frombuffer(audio, dtype=np.int16).astype(np.float32) / 32768.0

        with torch.no_grad():
            x = torch.from_numpy(pcm).float().unsqueeze(0)
            enhanced = enhance(self._model, self._df_state, x, pad=True, atten_lim_db=6)
            enhanced = enhanced.squeeze(0).cpu().numpy() * self._post_gain

        # Convert float32 → int16 PCM
        return np.clip(enhanced * 32768.0, -32768, 32767).astype(np.int16).tobytes()
