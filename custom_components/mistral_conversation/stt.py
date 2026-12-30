"""Speech-to-Text platform for Mistral AI using Voxtral."""
from __future__ import annotations

import io
import logging
import wave
from collections.abc import AsyncIterable

import aiohttp
from homeassistant.components.stt import (
    AudioBitRates,
    AudioChannels,
    AudioCodecs,
    AudioFormats,
    AudioSampleRates,
    SpeechMetadata,
    SpeechResult,
    SpeechResultState,
    SpeechToTextEntity,
)
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from . import MistralConfigEntry
from ._home_names import HomeNames
from .api import describe_error, read_json
from .const import (
    CONF_STT_HOME_NAMES,
    CONF_STT_MODEL,
    DEFAULT_STT_HOME_NAMES,
    DEFAULT_STT_MODEL,
)
from .entity import STT_DEVICE, MistralEntity

_LOGGER = logging.getLogger(__name__)

# Cloud service: nothing polls, calls may run in parallel.
PARALLEL_UPDATES = 0

# BCP-47 code → display name (exposed via supported_languages so HA can
# show a language picker in the Voice Assistants dialog). Keep the existing
# language choices when upgrading to Voxtral 3, which supports more languages.
LANGUAGE_OPTIONS: list[tuple[str, str]] = [
    ("ar", "Arabic"),
    ("de", "German"),
    ("en", "English"),
    ("es", "Spanish"),
    ("fr", "French"),
    ("hi", "Hindi"),
    ("it", "Italian"),
    ("ja", "Japanese"),
    ("ko", "Korean"),
    ("nl", "Dutch"),
    ("pt", "Portuguese"),
    ("ru", "Russian"),
    ("zh", "Chinese"),
]


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: MistralConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up the Voxtral STT entity."""
    async_add_entities([MistralSTTEntity(config_entry)])


class MistralSTTEntity(MistralEntity, SpeechToTextEntity):
    """Mistral AI / Voxtral speech-to-text — separate device from conversation entity.

    Language selection is handled entirely by the HA Voice Assistants dialog
    (Settings → Voice Assistants → Speech-to-text language). HA passes the
    selected language via SpeechMetadata.language; no duplicate setting is
    needed in the integration options.

    If no language is selected in the voice assistant (metadata.language is
    empty), Voxtral uses automatic language detection.
    """

    _device = STT_DEVICE
    _attr_name = "Mistral AI STT (Voxtral)"

    def __init__(self, entry: MistralConfigEntry) -> None:
        super().__init__(entry, "stt")
        # Only set when the option is on; changing it reloads the entry.
        self._home_names: HomeNames | None = None

    async def async_added_to_hass(self) -> None:
        """Keep the names from the home up to date, if the option is on."""
        await super().async_added_to_hass()
        if self._entry.options.get(CONF_STT_HOME_NAMES, DEFAULT_STT_HOME_NAMES):
            self._home_names = HomeNames(self.hass)
            for unsubscribe in self._home_names.async_listen():
                self.async_on_remove(unsubscribe)

    def _device_model(self) -> str:
        return self._entry.options.get(CONF_STT_MODEL, DEFAULT_STT_MODEL)

    @property
    def supported_languages(self) -> list[str]:
        """Expose supported languages so HA can show the language picker."""
        return [code for code, _ in LANGUAGE_OPTIONS]

    @property
    def supported_formats(self) -> list[AudioFormats]:
        return [AudioFormats.WAV]

    @property
    def supported_codecs(self) -> list[AudioCodecs]:
        return [AudioCodecs.PCM]

    @property
    def supported_bit_rates(self) -> list[AudioBitRates]:
        return [AudioBitRates.BITRATE_16]

    @property
    def supported_sample_rates(self) -> list[AudioSampleRates]:
        return [AudioSampleRates.SAMPLERATE_16000]

    @property
    def supported_channels(self) -> list[AudioChannels]:
        return [AudioChannels.CHANNEL_MONO]

    async def async_process_audio_stream(
        self,
        metadata: SpeechMetadata,
        stream: AsyncIterable[bytes],
    ) -> SpeechResult:
        """Collect raw PCM from HA pipeline, wrap in WAV, transcribe via Voxtral.

        Language comes from metadata.language, which HA populates from the
        voice assistant pipeline language setting. If empty, Voxtral will
        automatically detect the spoken language.
        """
        pcm_data = b""
        async for chunk in stream:
            pcm_data += chunk

        if not pcm_data:
            _LOGGER.warning("STT: received empty audio stream")
            return SpeechResult("", SpeechResultState.ERROR)

        # Language is set in the Voice Assistants dialog; empty = auto-detect
        lang_code = (metadata.language or "").strip()
        model = self._entry.options.get(CONF_STT_MODEL, DEFAULT_STT_MODEL)
        names = self._home_names.async_get() if self._home_names else []

        _LOGGER.debug(
            "STT: %d bytes PCM — rate=%s channels=%s bits=%s lang=%s model=%s"
            " names=%d",
            len(pcm_data),
            metadata.sample_rate,
            metadata.channel,
            metadata.bit_rate,
            lang_code or "auto",
            model,
            len(names),
        )

        # HA always delivers raw PCM frames — always wrap in a proper WAV container
        wav_bytes = _pcm_to_wav(
            pcm_data,
            sample_rate=int(metadata.sample_rate),
            channels=int(metadata.channel),
            sample_width=int(metadata.bit_rate) // 8,
        )

        def build_form() -> aiohttp.FormData:
            # A FormData can only be sent once, so a 429 retry needs a new one.
            form = aiohttp.FormData()
            form.add_field(
                "file",
                wav_bytes,
                filename="audio.wav",
                content_type="application/octet-stream",
            )
            form.add_field("model", model)
            if lang_code:
                form.add_field("language", lang_code)
            for name in names:
                # Mistral wants the field repeated, once per name.
                form.add_field("context_bias", name)
            return form

        try:
            # Multipart: the client sends only the Authorization header.
            async with self._client.transcribe(build_form, model=model) as resp:
                result = await read_json(resp)

        except HomeAssistantError as err:
            # The STT API reports failure through the result state, not by
            # raising; the pipeline then tells the user it did not understand.
            _LOGGER.error("Mistral STT request failed: %s", describe_error(err))
            return SpeechResult("", SpeechResultState.ERROR)

        text = result.get("text")
        text = text.strip() if isinstance(text, str) else ""
        if not text:
            _LOGGER.warning("Voxtral returned empty transcription")
            return SpeechResult("", SpeechResultState.ERROR)

        _LOGGER.debug("Voxtral transcription: %s", text)
        return SpeechResult(text, SpeechResultState.SUCCESS)


def _pcm_to_wav(
    pcm_data: bytes, sample_rate: int, channels: int, sample_width: int
) -> bytes:
    """Wrap raw PCM bytes in a RIFF/WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_data)
    return buf.getvalue()
