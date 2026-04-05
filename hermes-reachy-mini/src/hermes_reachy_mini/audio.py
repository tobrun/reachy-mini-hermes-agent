"""Audio capture and wake word detection for Reachy Mini."""

from __future__ import annotations

import asyncio
import logging
import os
from collections import deque
from dataclasses import dataclass

import numpy as np

from hermes_reachy_mini.config import Config

logger = logging.getLogger(__name__)


@dataclass
class AudioChunk:
    """A chunk of captured audio."""

    data: np.ndarray
    sample_rate: int
    timestamp: float


class AudioCapture:
    """Captures audio from Reachy Mini's microphone."""

    def __init__(self, config: Config, reachy_mini=None):
        self.config = config
        self.reachy = reachy_mini
        self._running = False
        self._buffer: deque[np.ndarray] = deque(maxlen=1000)
        self._device_id = None
        self._use_local_mic = config.reachy_media_backend == "no_media"

        if config.audio_device:
            self._device_id = self._find_device(config.audio_device)
            self._use_local_mic = True

    def _find_device(self, device_name: str) -> int | None:
        """Find audio device by name."""
        try:
            import sounddevice as sd
            devices = sd.query_devices()
            for i, d in enumerate(devices):
                if device_name.lower() in d['name'].lower() and d['max_input_channels'] > 0:
                    logger.info(f"Using audio device: {d['name']} (index {i})")
                    return i
            logger.warning(f"Audio device '{device_name}' not found, using default")
            return None
        except Exception as e:
            logger.error(f"Error finding audio device: {e}")
            return None

    async def start(self) -> None:
        """Start audio capture."""
        self._running = True
        if self._use_local_mic:
            if self._device_id is not None:
                logger.info(f"Audio: local mic (device: {self.config.audio_device}, id: {self._device_id})")
            else:
                logger.info("Audio: local mic (default device)")
                try:
                    import sounddevice as sd
                    logger.info(f"Default input device: {sd.query_devices(kind='input')['name']}")
                except Exception:
                    pass
        else:
            logger.info("Audio: Reachy Mini built-in mic")

    async def stop(self) -> None:
        """Stop audio capture."""
        self._running = False
        self._close_input_stream()
        logger.info("Audio capture stopped")

    async def capture_utterance(
        self,
        prefill: np.ndarray | None = None,
    ) -> np.ndarray | None:
        """Capture a complete utterance (speech followed by silence).

        Args:
            prefill: Optional audio already captured (e.g. trailing audio from
                     wake word detection). Prepended to the utterance; if it
                     contains speech energy the VAD starts in "speech detected"
                     mode, handling the "wake-word + command in one breath" case.
        """
        if not self._running:
            return None

        frames: list[np.ndarray] = []
        silence_frames = 0
        # Chunk size varies: 1024 for sounddevice, 320 for Reachy WebRTC
        chunk_size = 320 if not self._use_local_mic else 1024
        max_silence_frames = int(self.config.silence_duration * self.config.sample_rate / chunk_size)
        max_frames = int(self.config.max_recording_duration * self.config.sample_rate / chunk_size)
        speech_detected = False
        energy_samples = []

        # Handle prefill from wake word detector (trailing audio)
        if prefill is not None and len(prefill) > 0:
            if np.abs(prefill).mean() > self.config.silence_threshold:
                speech_detected = True
                logger.info("Speech detected in prefill (wake-word-in-one-breath)")
            for start in range(0, len(prefill), chunk_size):
                frames.append(prefill[start: start + chunk_size])

        try:
            use_reachy_mic = (
                not self._use_local_mic
                and self.reachy
                and hasattr(self.reachy, "media")
            )
            if use_reachy_mic:
                self.reachy.media.start_recording()
                logger.debug("Started Reachy Mini audio recording")

            while self._running and len(frames) < max_frames:
                if use_reachy_mic:
                    chunk = await asyncio.to_thread(
                        self.reachy.media.get_audio_sample
                    )
                else:
                    chunk = await self._read_local_mic(1024)

                if chunk is None:
                    await asyncio.sleep(0.01)
                    continue

                if not isinstance(chunk, np.ndarray):
                    chunk = np.frombuffer(chunk, dtype=np.int16).astype(np.float32) / 32768.0

                # Convert stereo to mono if needed
                if chunk.ndim == 2:
                    chunk = chunk.mean(axis=1)

                energy = np.abs(chunk).mean()
                energy_samples.append(energy)

                if len(energy_samples) % 32 == 0:
                    avg_energy = np.mean(energy_samples[-32:])
                    max_energy = np.max(energy_samples[-32:])
                    logger.info(
                        f"Audio: avg={avg_energy:.4f}, max={max_energy:.4f} "
                        f"(threshold: {self.config.silence_threshold})"
                    )

                if energy > self.config.silence_threshold:
                    if not speech_detected:
                        logger.info("Speech detected!")
                    speech_detected = True
                    silence_frames = 0
                    frames.append(chunk)
                elif speech_detected:
                    silence_frames += 1
                    frames.append(chunk)

                    if silence_frames >= max_silence_frames:
                        logger.info("End of speech detected")
                        break

                await asyncio.sleep(0.001)

        except Exception as e:
            logger.error(f"Error capturing audio: {e}")
            return None
        finally:
            if use_reachy_mic:
                try:
                    self.reachy.media.stop_recording()
                except Exception:
                    pass

        if not frames or not speech_detected:
            return None

        audio = np.concatenate(frames)
        duration = len(audio) / self.config.sample_rate
        logger.info(f"Captured {duration:.2f}s of audio ({len(frames)} chunks, {len(audio)} samples)")
        return audio

    async def _read_local_mic(self, frames: int) -> np.ndarray | None:
        """Read from local microphone using sounddevice."""
        try:
            import sounddevice as sd

            if not hasattr(self, '_input_stream') or self._input_stream is None:
                self._input_stream = sd.InputStream(
                    samplerate=self.config.sample_rate,
                    channels=1,
                    dtype=np.float32,
                    device=self._device_id,
                    blocksize=frames,
                )
                self._input_stream.start()
                logger.debug(f"Started audio input stream on device {self._device_id}")

            data, overflowed = self._input_stream.read(frames)
            if overflowed:
                logger.warning("Audio buffer overflow - some audio was lost")
            return data.flatten()

        except ImportError:
            logger.warning("sounddevice not available for local mic")
            return None
        except Exception as e:
            logger.error(f"Error reading local mic: {e}")
            return None

    def _close_input_stream(self):
        """Close the input stream if open."""
        if hasattr(self, '_input_stream') and self._input_stream is not None:
            try:
                self._input_stream.stop()
                self._input_stream.close()
            except Exception:
                pass
            self._input_stream = None


class AudioWakeWordDetector:
    """Audio-level wake word detection using openwakeword.

    Streams raw audio in 1280-sample (80ms) chunks through an openwakeword
    model before any Whisper STT runs. Raises RuntimeError on init if the
    model cannot be loaded.
    """

    OWW_CHUNK_SIZE = 1280  # 80ms at 16kHz, required by openwakeword

    def __init__(
        self,
        wake_word: str,
        model_path: str | None = None,
        threshold: float = 0.5,
    ):
        self.wake_word = wake_word.lower()
        self.model_path = model_path
        self.threshold = threshold
        self._model = None
        self._model_key: str | None = None
        self._load_model()

    def _load_model(self) -> None:
        """Load the openwakeword model. Raises RuntimeError on failure."""
        try:
            from openwakeword.model import Model
        except ImportError as e:
            raise RuntimeError(
                "openwakeword is not installed. "
                "Install it with: pip install openwakeword"
            ) from e

        if self.model_path:
            # User-supplied custom model (.onnx or .tflite)
            if not os.path.exists(self.model_path):
                raise RuntimeError(
                    f"Wake word model file not found: {self.model_path}"
                )
            self._model = Model(
                wakeword_models=[self.model_path],
                inference_framework="onnx",
            )
            self._model_key = os.path.splitext(os.path.basename(self.model_path))[0]
        else:
            # Derive model name from wake word string
            model_name = self.wake_word.replace(" ", "_").replace("-", "_")
            try:
                self._model = Model(
                    wakeword_models=[model_name],
                    inference_framework="onnx",
                )
                self._model_key = model_name
            except Exception as e:
                raise RuntimeError(
                    f"Could not load openwakeword model '{model_name}' for wake word "
                    f"'{self.wake_word}'. "
                    "Use --wake-word-model to specify a custom .onnx model path, "
                    "or choose a built-in wake word (e.g. ok_jarvis, hey_jarvis, alexa)."
                ) from e

        logger.info(
            f"openwakeword model loaded: key={self._model_key!r}, "
            f"threshold={self.threshold}"
        )

    async def wait_for_wake_word(self, audio_capture: AudioCapture) -> np.ndarray:
        """Stream audio until the wake word is detected.

        Returns trailing audio that arrived around the detection point. This
        may contain the start of a command if the user spoke "wake word +
        command" in one breath. Pass the returned array as the ``prefill``
        argument to ``AudioCapture.capture_utterance()`` to handle that case.

        Returns an empty float32 array if the audio capture is stopped before
        the wake word fires.
        """
        # Keep ~2 seconds of trailing audio so we can hand back any command
        # that was spoken together with the wake word.
        max_trailing_chunks = int(
            2.0 * audio_capture.config.sample_rate / self.OWW_CHUNK_SIZE
        )
        trailing: deque[np.ndarray] = deque(maxlen=max_trailing_chunks)

        use_reachy_mic = (
            not audio_capture._use_local_mic
            and audio_capture.reachy
            and hasattr(audio_capture.reachy, "media")
        )

        if use_reachy_mic:
            audio_capture.reachy.media.start_recording()

        # Accumulate raw samples until we have a full OWW_CHUNK_SIZE block
        accumulator: list[np.ndarray] = []
        accumulated_samples = 0

        try:
            logger.debug(
                f'Streaming audio for wake word "{self.wake_word}" '
                "(openwakeword)..."
            )
            while audio_capture._running:
                # Pull a raw chunk from whichever mic source is active
                if use_reachy_mic:
                    raw = await asyncio.to_thread(
                        audio_capture.reachy.media.get_audio_sample
                    )
                else:
                    # 100 ms per read
                    raw = await audio_capture._read_local_mic(
                        audio_capture.config.sample_rate // 10
                    )

                if raw is None:
                    await asyncio.sleep(0.01)
                    continue

                if not isinstance(raw, np.ndarray):
                    raw = (
                        np.frombuffer(raw, dtype=np.int16).astype(np.float32)
                        / 32768.0
                    )

                if raw.ndim == 2:
                    raw = raw.mean(axis=1)

                # openwakeword expects int16
                raw_int16 = (raw * 32767).astype(np.int16)
                accumulator.append(raw_int16)
                accumulated_samples += len(raw_int16)

                # Process full 1280-sample chunks
                while accumulated_samples >= self.OWW_CHUNK_SIZE:
                    combined = np.concatenate(accumulator)
                    chunk_int16 = combined[: self.OWW_CHUNK_SIZE]
                    remainder = combined[self.OWW_CHUNK_SIZE :]
                    accumulator = [remainder] if len(remainder) > 0 else []
                    accumulated_samples = len(remainder)

                    # Store float32 copy in trailing deque
                    trailing.append(chunk_int16.astype(np.float32) / 32767.0)

                    prediction = self._model.predict(chunk_int16)
                    score = prediction.get(self._model_key, 0.0)
                    if isinstance(score, (list, np.ndarray)):
                        score = float(score[-1])
                    else:
                        score = float(score)

                    if score >= self.threshold:
                        logger.info(
                            f"Wake word '{self.wake_word}' detected "
                            f"(score={score:.3f}, threshold={self.threshold})"
                        )
                        trailing_audio = (
                            np.concatenate(list(trailing))
                            if trailing
                            else np.array([], dtype=np.float32)
                        )
                        return trailing_audio

                await asyncio.sleep(0.001)

        finally:
            if use_reachy_mic:
                try:
                    audio_capture.reachy.media.stop_recording()
                except Exception:
                    pass

        return np.array([], dtype=np.float32)
