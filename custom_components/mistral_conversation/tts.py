"""Text-to-Speech platform for Mistral AI.

Two operating modes selectable via integration options (CONF_TTS_MODE):

* ``stream``: uses the streaming /v1/audio/speech endpoint with
  ``response_format=wav`` and ``stream=true``. Mistral returns Server-Sent
  Events containing base64-encoded WAV chunks while synthesis is still in
  progress. For multi-sentence LLM responses, sentences are extracted from
  the incoming token stream and dispatched to Mistral with bounded
  concurrency. Audio is reassembled in strict sentence order. Every sentence
  worker strips its own WAV header and hands it over separately; the stream
  starts with the header of the first sentence that actually delivers audio
  (so a failing sentence 0 no longer leaves the stream without a header),
  followed by raw PCM samples from all sentences. If no sentence delivers
  audio although sentences were sent to Mistral, a HomeAssistantError is
  raised instead of returning an empty stream. If there was nothing to send
  (e.g. an emoji-only reply), the stream simply ends.
  The pipeline keeps up to TTS_MAX_INFLIGHT_SENTENCES Mistral requests in
  flight simultaneously while preserving playback order.

* ``batch``: single-shot path that POSTs the full message and waits for the
  whole mp3 (returned as base64 in a JSON body) before yielding any audio.
  ``async_get_tts_audio`` always uses this path regardless of the setting,
  so direct ``tts.speak`` service calls keep working. When CONF_TTS_MODE is
  ``batch``, ``async_stream_tts_audio`` also delegates here via the base
  class default implementation.

Both modes support an optional volume boost (CONF_TTS_GAIN_DB, 0 = off).
Mistral has no volume parameter, so the 16-bit PCM is scaled here with a soft
limiter. Streaming scales every sentence's PCM after its WAV header; batch asks
for wav instead of mp3, scales it in the executor and returns wav.
"""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import struct
import time
import wave
from collections.abc import AsyncGenerator
from typing import Any

from homeassistant.components.tts import (
    TextToSpeechEntity,
    TTSAudioRequest,
    TTSAudioResponse,
    TtsAudioType,
    Voice,
)
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from . import MistralConfigEntry
from ._streaming import (
    PcmGain,
    apply_gain,
    has_speakable_content,
    iter_sse_audio_chunks,
    pop_complete_sentences,
    wav_is_pcm16,
)
from ._voices import build_voice_list
from .api import (
    describe_error,
    is_unrecoverable,
    mistral_error,
    read_json,
    translate_stream,
)
from .const import (
    CONF_TTS_GAIN_DB,
    CONF_TTS_MODE,
    CONF_TTS_MODEL,
    DEFAULT_TTS_GAIN_DB,
    DEFAULT_TTS_MODE,
    DEFAULT_TTS_MODEL,
    DEFAULT_TTS_VOICE,
    TTS_CLAUSE_FLUSH_CHARS,
    TTS_GAIN_DB_MAX,
    TTS_INTER_SENTENCE_SILENCE_BYTES,
    TTS_LANGUAGES,
    TTS_MAX_INFLIGHT_SENTENCES,
    TTS_MIN_SENTENCE_CHARS,
    TTS_MODE_BATCH,
    TTS_WAV_HEADER_SIZE,
)
from .entity import TTS_DEVICE, MistralEntity

_LOGGER = logging.getLogger(__name__)

# Cloud service: nothing polls, calls may run in parallel.
PARALLEL_UPDATES = 0

# Pre-computed once at import. ``bytes(N)`` materialises N zero bytes — valid
# PCM silence at any sample rate / channel count. Yielded between sentences
# in the pipelined streaming engine to produce natural inter-sentence pauses.
_INTER_SENTENCE_SILENCE: bytes = bytes(TTS_INTER_SENTENCE_SILENCE_BYTES)
_INTER_SENTENCE_SILENCE_MS = 300


def _silence_for_header(header: bytes) -> bytes:
    """Return 300 ms of PCM silence matching the format in a WAV *header*.

    Reads channels (offset 22), sample rate (offset 24) and bits per sample
    (offset 34), all little-endian. If the header looks wrong, fall back to
    the constant silence, which assumes Mistral's usual 24 kHz / 16-bit / mono.
    """
    try:
        channels, sample_rate = struct.unpack_from("<HI", header, 22)
        (bits,) = struct.unpack_from("<H", header, 34)
    except struct.error:
        return _INTER_SENTENCE_SILENCE
    if not (1 <= channels <= 8 and 1 <= sample_rate <= 192_000):
        return _INTER_SENTENCE_SILENCE
    if bits < 8 or bits % 8:
        return _INTER_SENTENCE_SILENCE
    frame_bytes = channels * bits // 8
    return bytes(sample_rate * _INTER_SENTENCE_SILENCE_MS // 1000 * frame_bytes)


def _no_audio_hint(err: BaseException | None) -> str:
    """What to check when no sentence delivered audio, judged by the last error."""
    key = getattr(err, "translation_key", None)
    if key == "rate_limited":
        return (
            "Check that your Mistral account has API access "
            "(pay-as-you-go with credits)."
        )
    if key == "invalid_auth":
        return "Check the API key."
    if key == "api_error":
        placeholders = getattr(err, "translation_placeholders", None) or {}
        if placeholders.get("status") in ("400", "404", "422"):
            return "Check the voice ID."
    return "See the Home Assistant log."


def _boost_wav(wav_bytes: bytes, gain_db: float) -> bytes | None:
    """Return *wav_bytes* with its volume raised, or None if it is not 16-bit PCM.

    Blocking (decode, scale, re-wrap): run it in the executor.
    """
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as reader:
            channels, width, rate = (
                reader.getnchannels(),
                reader.getsampwidth(),
                reader.getframerate(),
            )
            frames = reader.readframes(reader.getnframes())
    except (wave.Error, EOFError):
        return None
    if width != 2:
        return None
    out = io.BytesIO()
    with wave.open(out, "wb") as writer:
        writer.setnchannels(channels)
        writer.setsampwidth(width)
        writer.setframerate(rate)
        writer.writeframes(apply_gain(frames, gain_db))
    return out.getvalue()


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: MistralConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up the Mistral AI TTS entity."""
    async_add_entities([MistralTTSEntity(config_entry)])


# ---------------------------------------------------------------------------
# Entity
# ---------------------------------------------------------------------------


class MistralTTSEntity(MistralEntity, TextToSpeechEntity):
    """Mistral AI text-to-speech entity.

    Voice selection priority (highest to lowest):
      1. Voice Assistants dialog (Settings → Voice Assistants → Text-to-speech
         voice). HA passes this selection via options["voice"] in each call.
      2. Built-in DEFAULT_TTS_VOICE. Used as fallback when no voice is chosen
         in the Voice Assistants dialog or when TTS is called from an
         automation without an explicit voice option.
    """

    _device = TTS_DEVICE
    _attr_name = "Mistral AI TTS"

    def __init__(self, entry: MistralConfigEntry) -> None:
        super().__init__(entry, "tts")
        # The account's voices, from GET /v2/audio/voices. None means "not
        # fetched yet"; the picker then shows no voices. There is no static
        # fallback: only voices that really exist on the account are offered.
        # Keep language metadata so each assistant can get its own ordering.
        self._voice_cache: list[dict[str, Any]] | None = None
        # The "boost not applied" warning is logged once per entity.
        self._gain_skip_logged = False

    def _device_model(self) -> str:
        return self._tts_model()

    def _tts_model(self) -> str:
        """The Voxtral TTS model chosen in the options."""
        return self._entry.options.get(CONF_TTS_MODEL, DEFAULT_TTS_MODEL)

    def _gain_db(self) -> float:
        """The configured volume boost in dB, clamped to 0..TTS_GAIN_DB_MAX."""
        try:
            gain = float(self._entry.options.get(CONF_TTS_GAIN_DB, DEFAULT_TTS_GAIN_DB))
        except (TypeError, ValueError):
            return 0.0
        return max(0.0, min(float(TTS_GAIN_DB_MAX), gain))

    def _log_gain_skipped(self) -> None:
        if not self._gain_skip_logged:
            self._gain_skip_logged = True
            _LOGGER.warning(
                "Mistral TTS audio is not 16-bit PCM WAV; the volume boost is not applied"
            )

    async def async_added_to_hass(self) -> None:
        """Fetch the account's voice list once the entity is registered.

        async_get_supported_voices() is a synchronous HA callback and cannot
        await, so the network round-trip to GET /v2/audio/voices has to
        happen here and be cached. If it fails the picker stays empty until
        the "Refresh voices" button succeeds.

        The fetch runs in the background: rate-limit retries must not hold up
        Home Assistant's TTS platform setup.
        """
        await super().async_added_to_hass()
        self._runtime.tts_entity = self
        self._entry.async_create_background_task(
            self.hass, self.async_refresh_voices(), "mistral_fetch_voices"
        )

    async def async_will_remove_from_hass(self) -> None:
        """Unregister so the refresh button never talks to a removed entity."""
        runtime = getattr(self._entry, "runtime_data", None)
        if runtime is not None and runtime.tts_entity is self:
            runtime.tts_entity = None
        await super().async_will_remove_from_hass()

    async def async_refresh_voices(self) -> bool:
        """Re-fetch the account's voices; return False if that failed.

        A failed fetch keeps the last good list, so one bad request never
        empties the picker.
        """
        voices = await self._async_fetch_voices()
        if voices is None:
            return False
        self._voice_cache = voices
        return True

    @property
    def default_language(self) -> str:
        """Return default language — Mistral TTS is language-agnostic."""
        return "en"

    @property
    def supported_languages(self) -> list[str]:
        """Languages Voxtral TTS supports (see TTS_LANGUAGES)."""
        return list(TTS_LANGUAGES)

    @property
    def supported_options(self) -> list[str]:
        return ["voice"]

    @property
    def default_options(self) -> dict[str, Any]:
        """Return the built-in default voice as fallback."""
        return {"voice": DEFAULT_TTS_VOICE}

    def async_get_supported_voices(self, language: str) -> list[Voice]:
        """Return the account's voices for the Voice Assistants dialog.

        Matching languages come first, with custom voices before presets in
        each group. All other voices stay available. Empty only until the
        first successful fetch.
        """
        return [
            Voice(voice_id=voice_id, name=label)
            for voice_id, label in build_voice_list(self._voice_cache or [], language)
        ]

    async def _async_fetch_voices(self) -> list[dict[str, Any]] | None:
        """Fetch all voices (presets + custom) from the Mistral account.

        GET /v2/audio/voices returns ``data`` and ``next_page_token``.
        Follow each cursor until the last page, keeping the previous cache
        if any page fails or returns an invalid cursor.

        Each item carries a separate ``id`` (used as voice_id in synthesis)
        and ``name`` (shown in the picker, made readable by
        ``build_voice_list``). Returns None on any failure — network error,
        timeout, non-2xx, empty list — so the caller can keep the last good
        list.
        """
        all_items: list[dict[str, Any]] = []
        page_token: str | None = None
        seen_tokens: set[str] = set()

        try:
            while True:
                data = await self._runtime.client.list_voices(page_token, 100)
                items = data.get("data")
                if not isinstance(items, list) or any(
                    not isinstance(item, dict) for item in items
                ):
                    raise mistral_error("invalid_response")
                all_items.extend(items)
                page_token = data.get("next_page_token")
                if page_token is None:
                    break
                if (
                    not isinstance(page_token, str)
                    or not page_token
                    or page_token in seen_tokens
                ):
                    raise mistral_error("invalid_response")
                seen_tokens.add(page_token)
        except HomeAssistantError as err:
            _LOGGER.warning("Mistral voices fetch failed (%s).", describe_error(err))
            return None

        if not build_voice_list(all_items):
            _LOGGER.warning("Mistral voices list is empty.")
            return None

        _LOGGER.debug("Loaded %d Mistral voices from account", len(all_items))
        return all_items

    # ------------------------------------------------------------------
    # Batch path
    # Always used by direct tts.speak service calls. Also used by
    # async_stream_tts_audio's base-class fallback when CONF_TTS_MODE
    # is 'batch'.
    # ------------------------------------------------------------------
    async def async_get_tts_audio(
        self,
        message: str,
        language: str,
        options: dict[str, Any],
    ) -> TtsAudioType:
        """Synthesise speech via the Mistral audio/speech endpoint.

        Voice priority: options["voice"] (from the Voice Assistants dialog or
        a tts.speak call) wins over the built-in DEFAULT_TTS_VOICE.
        """
        voice = options.get("voice") or DEFAULT_TTS_VOICE

        # With a volume boost the audio is scaled here, which needs raw PCM,
        # so ask for wav; without one nothing changes (mp3).
        gain_db = self._gain_db()
        payload = {
            "model": self._tts_model(),
            "input": message,
            "voice_id": voice,
            "response_format": "wav" if gain_db > 0 else "mp3",
        }

        async with self._runtime.client.speech(
            payload, voice=voice, timeout=30
        ) as resp:
            # Mistral returns JSON with base64-encoded MP3 in audio_data
            data = await read_json(resp)
        audio_b64 = data.get("audio_data", "")
        if not audio_b64:
            _LOGGER.error("Mistral TTS returned empty audio_data (voice=%s)", voice)
            raise mistral_error("empty_response")
        audio_bytes = base64.b64decode(audio_b64)

        _LOGGER.debug(
            "Mistral TTS (batch): synthesised %d bytes (voice=%s)",
            len(audio_bytes),
            voice,
        )
        if gain_db <= 0:
            return "mp3", audio_bytes
        boosted = await self.hass.async_add_executor_job(
            _boost_wav, audio_bytes, gain_db
        )
        if boosted is None:
            self._log_gain_skipped()
            return "wav", audio_bytes
        return "wav", boosted

    # ------------------------------------------------------------------
    # Streaming path
    # ------------------------------------------------------------------
    async def async_stream_tts_audio(self, request: TTSAudioRequest) -> TTSAudioResponse:
        """Stream WAV audio while the LLM is still generating its reply.

        For CONF_TTS_MODE == 'batch' we defer to the inherited default which
        collects the full message and calls ``async_get_tts_audio``.
        """
        # Diagnostic: when is HA actually invoking us? Compare this timestamp
        # against the pipeline's "tts_start_streaming: true" event time to see
        # where time is being lost in the LLM-to-TTS pipeline.
        _LOGGER.debug("async_stream_tts_audio called at monotonic=%.3fs", time.monotonic())

        mode = self._entry.options.get(CONF_TTS_MODE, DEFAULT_TTS_MODE)
        if mode == TTS_MODE_BATCH:
            return await super().async_stream_tts_audio(request)

        voice = request.options.get("voice") or DEFAULT_TTS_VOICE

        return TTSAudioResponse(
            extension="wav",
            data_gen=self._pipelined_stream(request.message_gen, voice),
        )

    # ------------------------------------------------------------------
    # Pipelined per-sentence streaming engine
    # ------------------------------------------------------------------
    async def _pipelined_stream(
        self,
        message_gen: AsyncGenerator[str],
        voice: str,
    ) -> AsyncGenerator[bytes]:
        """Aggressive sentence-pipelined TTS generator.

        Architecture::

            message_gen ─► producer ─► outer_q (FIFO of inner queues)
                              │            │
                              │            ▼
                              ▼          consumer (this generator)
                        per-sentence
                        fetcher tasks
                        (≤ MAX_INFLIGHT
                        concurrent)

        * Producer reads tokens, segments to complete sentences, spawns one
          fetcher task per sentence, and pushes that sentence's inner audio
          queue onto the outer queue immediately (preserving order).
        * Each fetcher acquires a semaphore (bounding outbound concurrency),
          POSTs to Mistral, parses SSE, decodes base64 audio, strips the
          WAV header of *every* sentence and pushes it into its (unbounded)
          inner queue as a separate ``("header", bytes)`` item before that
          sentence's audio chunks.
        * Consumer (this method) drains inner queues in strict order. The
          output is a single contiguous WAV stream: the header of the first
          sentence that delivers audio (yielded exactly once, before any
          audio; later headers are ignored), then the PCM samples of all
          sentences. A brief silence, sized from that header, is inserted
          only between sentences that really delivered audio. A failed
          sentence is skipped; if sentences were sent but none delivered
          any audio, a HomeAssistantError is raised. If no sentence was sent
          at all (e.g. emoji-only reply), the stream ends silently.
        * A sentence that fails with an error no other sentence can survive
          (``is_unrecoverable``: invalid key, rate limit) stops the pipeline:
          nothing new is dispatched and queued sentences are not started. The
          error then ends the stream like any "no audio" case.
        """
        sem = asyncio.Semaphore(TTS_MAX_INFLIGHT_SENTENCES)
        outer_q: asyncio.Queue[asyncio.Queue[Any] | None] = asyncio.Queue()
        fetch_tasks: list[asyncio.Task] = []
        end_marker = object()
        # Set when a sentence fails with an error no later sentence can
        # survive (invalid key, rate limit): nothing more is sent to Mistral.
        stop = asyncio.Event()

        async def fetch_sentence(idx: int, text: str) -> asyncio.Queue:
            # Unbounded queue: avoids a cancellation-time deadlock where a
            # worker stuck on ``await inner.put(...)`` (queue at maxsize) can't
            # reach its finally block, leaving the consumer's ``gather`` to
            # wait forever. Memory ceiling is per-sentence audio size ×
            # in-flight count (a few MB worst-case), which is fine on any HA
            # host. Backpressure on the wire still applies because Mistral
            # streams chunks at their generation rate.
            inner: asyncio.Queue = asyncio.Queue()

            async def worker() -> None:
                try:
                    async with sem:
                        if stop.is_set():
                            # Queued behind a sentence that failed for good.
                            return
                        _LOGGER.debug(
                            "TTS sentence %d START (%d chars)",
                            idx,
                            len(text),
                        )
                        await self._stream_one_sentence_into(text, voice, inner, idx=idx)
                        _LOGGER.debug("TTS sentence %d DONE", idx)
                except asyncio.CancelledError:
                    raise
                except Exception as err:  # noqa: BLE001 - forward any per-sentence failure to the consumer instead of crashing the pipeline
                    _LOGGER.warning("TTS sentence %d failed: %s", idx, err)
                    if isinstance(err, HomeAssistantError) and is_unrecoverable(err):
                        stop.set()
                    await inner.put(err)
                finally:
                    await inner.put(end_marker)

            fetch_tasks.append(asyncio.create_task(worker()))
            return inner

        async def producer() -> None:
            try:
                token_buffer = ""
                next_idx = 0
                async for token in message_gen:
                    if stop.is_set():
                        return
                    if not token:
                        continue
                    token_buffer += token
                    sentences, token_buffer = pop_complete_sentences(
                        token_buffer, TTS_MIN_SENTENCE_CHARS, TTS_CLAUSE_FLUSH_CHARS
                    )
                    for sentence in sentences:
                        if stop.is_set():
                            return
                        inner = await fetch_sentence(next_idx, sentence)
                        await outer_q.put(inner)
                        next_idx += 1
                # Flush any trailing text without a terminator. Skip if it
                # has no speakable content (emoji- or punctuation-only) —
                # Mistral would reject it with HTTP 400. The segmenter
                # applies the same check via has_speakable_content() but
                # skips the min-length gate that the loop above uses, since
                # this is the last chance to emit whatever's left.
                trailing = token_buffer.strip()
                if trailing and has_speakable_content(trailing) and not stop.is_set():
                    inner = await fetch_sentence(next_idx, trailing)
                    await outer_q.put(inner)
            finally:
                await outer_q.put(None)

        producer_task = asyncio.create_task(producer())

        try:
            header_sent = False
            silence = _INTER_SENTENCE_SILENCE
            sentences_with_audio = 0
            last_error: BaseException | None = None
            sentences_sent = 0
            while True:
                inner = await outer_q.get()
                if inner is None:
                    # Only an error if sentences were actually sent to Mistral;
                    # nothing to speak (e.g. emoji-only reply) ends silently.
                    if sentences_sent and not header_sent:
                        detail = f" (last error: {last_error})" if last_error else ""
                        raise HomeAssistantError(
                            "Mistral TTS returned no audio for any sentence"
                            f"{detail}. {_no_audio_hint(last_error)}"
                        )
                    return
                sentences_sent += 1
                sentence_header: bytes | None = None
                sentence_has_audio = False
                while True:
                    item = await inner.get()
                    if item is end_marker:
                        break
                    if isinstance(item, BaseException):
                        # Skip this sentence rather than aborting the whole
                        # stream — a single sentence's failure (e.g. Mistral
                        # 4xx, network blip) shouldn't truncate the rest of
                        # the response. The worker has already logged the
                        # specifics at WARNING level.
                        _LOGGER.warning("Skipping sentence due to error: %s", item)
                        last_error = item
                        break
                    if isinstance(item, tuple):
                        # ("header", bytes): held back until this sentence
                        # actually delivers audio.
                        sentence_header = item[1]
                        continue
                    # Audio chunk. The very first audio of the whole stream
                    # is preceded by that sentence's WAV header, exactly once.
                    if not header_sent and sentence_header is not None:
                        yield sentence_header
                        header_sent = True
                        silence = _silence_for_header(sentence_header)
                    # A brief silence between sentences that really delivered
                    # audio. Without it the back-to-back per-sentence Mistral
                    # calls concatenate with no gap — each call's audio ends
                    # at the last phoneme. Silence is plain zero PCM appended
                    # to the data subchunk (size = 0xFFFFFFFF, no length to
                    # update).
                    if not sentence_has_audio:
                        if sentences_with_audio > 0:
                            yield silence
                        sentence_has_audio = True
                        sentences_with_audio += 1
                    yield item
        finally:
            # Cleanup. The CancelledError raised by ``await producer_task``
            # below originates from *our* cancel of the producer, not from
            # this generator being cancelled — swallowing it does not lose
            # any caller-visible signal because Python's try/finally rule is
            # that if the finally block doesn't raise, the original exception
            # (be it CancelledError from a real cancel or GeneratorExit from
            # aclose) keeps propagating.
            if not producer_task.done():
                producer_task.cancel()
            try:
                await producer_task
            except asyncio.CancelledError:
                pass
            except Exception as err:  # noqa: BLE001 - already-cancelled cleanup path; swallow and log, don't propagate
                _LOGGER.debug("TTS producer ended with error: %s", err)
            for task in fetch_tasks:
                if not task.done():
                    task.cancel()
            if fetch_tasks:
                await asyncio.gather(*fetch_tasks, return_exceptions=True)

    async def _stream_one_sentence_into(
        self,
        text: str,
        voice: str,
        out_queue: asyncio.Queue,
        idx: int | None = None,
    ) -> None:
        """POST one sentence and pump SSE-decoded audio bytes into *out_queue*.

        The first TTS_WAV_HEADER_SIZE decoded bytes (the RIFF/WAVE header,
        possibly spread over several SSE frames) are collected and put into
        *out_queue* as one ``("header", bytes)`` item, followed by the plain
        PCM chunks. The consumer decides which sentence's header is used.

        *idx* is purely for log correlation with the surrounding START/DONE
        lines emitted by the worker; logic does not depend on it.
        """
        payload = {
            "model": self._tts_model(),
            "input": text,
            "voice_id": voice,
            "response_format": "wav",
            "stream": True,
        }
        header_buf = b""
        header_done = False
        # Volume boost: set once the header shows 16-bit PCM; None = untouched.
        gain: PcmGain | None = None
        gain_db = self._gain_db()
        request_start = time.monotonic()
        first_chunk_logged = False
        async with self._runtime.client.speech(
            payload, voice=voice, timeout=60
        ) as resp:
            async for audio in translate_stream(iter_sse_audio_chunks(resp)):
                if not first_chunk_logged:
                    # Time from POST to first decoded audio bytes — the
                    # actual TTFA contributed by Mistral. Logged before
                    # the optional header-strip so it reflects what the
                    # network delivered, not what we forwarded onward.
                    _LOGGER.debug(
                        "TTS sentence %s first audio chunk after %.3fs" " (%d decoded bytes)",
                        idx if idx is not None else "?",
                        time.monotonic() - request_start,
                        len(audio),
                    )
                    first_chunk_logged = True
                if not header_done:
                    header_buf += audio
                    if len(header_buf) < TTS_WAV_HEADER_SIZE:
                        continue
                    header_done = True
                    header = header_buf[:TTS_WAV_HEADER_SIZE]
                    await out_queue.put(("header", header))
                    if gain_db > 0:
                        if wav_is_pcm16(header):
                            gain = PcmGain(gain_db)
                        else:
                            self._log_gain_skipped()
                    audio = header_buf[TTS_WAV_HEADER_SIZE:]
                    if not audio:
                        continue
                if gain is not None:
                    audio = gain.process(audio)
                    if not audio:
                        continue
                await out_queue.put(audio)
            # An odd trailing byte (malformed audio) is passed on unscaled.
            if gain is not None and (tail := gain.flush()):
                await out_queue.put(tail)
