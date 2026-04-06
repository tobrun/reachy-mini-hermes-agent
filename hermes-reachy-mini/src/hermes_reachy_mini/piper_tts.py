"""Piper TTS support for Reachy Mini."""

from __future__ import annotations

import asyncio
import os
import tempfile
import wave
from dataclasses import dataclass
from typing import Any

_voice_cache: dict[str, Any] = {}


@dataclass(frozen=True)
class PiperConfig:
    model_path: str
    speaker_id: int | None = None
    use_cuda: bool = False


def load_piper_config(
    *,
    model_path: str | None = None,
    speaker_id: int | None = None,
    use_cuda: bool | None = None,
) -> PiperConfig:
    resolved_model_path = (
        model_path
        or os.getenv("REACHY_PIPER_MODEL")
        or os.getenv("PIPER_MODEL")
    )
    if not resolved_model_path:
        raise ValueError(
            "Missing Piper TTS model path: set REACHY_PIPER_MODEL to the path of your"
            " .onnx voice model file."
        )

    if speaker_id is None:
        env_speaker = os.getenv("REACHY_PIPER_SPEAKER") or os.getenv("PIPER_SPEAKER")
        speaker_id = int(env_speaker) if env_speaker else None

    if use_cuda is None:
        use_cuda = os.getenv("REACHY_PIPER_CUDA", "").lower() in ("1", "true", "yes")

    return PiperConfig(
        model_path=resolved_model_path,
        speaker_id=speaker_id,
        use_cuda=use_cuda,
    )


def _synthesize_sync(config: PiperConfig, text: str, output_path: str) -> None:
    from piper import PiperVoice  # type: ignore[import]

    voice = _voice_cache.get(config.model_path)
    if voice is None:
        voice = PiperVoice.load(config.model_path, use_cuda=config.use_cuda)
        _voice_cache[config.model_path] = voice

    with wave.open(output_path, "w") as wav_file:
        voice.synthesize(text, wav_file, speaker_id=config.speaker_id)


async def piper_tts_to_temp_audio_file(
    *,
    text: str,
    config: PiperConfig,
) -> str:
    if not text.strip():
        raise ValueError("Text must be non-empty.")

    with tempfile.NamedTemporaryFile(
        prefix="hermes_reachy_piper_",
        suffix=".wav",
        delete=False,
    ) as tmp:
        tmp_path = tmp.name

    await asyncio.to_thread(_synthesize_sync, config, text, tmp_path)
    return tmp_path
