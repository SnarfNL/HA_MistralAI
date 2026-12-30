"""Each platform end to end through HA, with the API mocked from fixtures."""
from __future__ import annotations

import io
import json
import wave

import pytest
import voluptuous as vol
from homeassistant.components import ai_task, conversation, stt, tts
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import chat_session, intent, selector
from homeassistant.setup import async_setup_component
from pytest_homeassistant_custom_component.common import MockConfigEntry
from pytest_homeassistant_custom_component.test_util.aiohttp import (
    AiohttpClientMocker,
    AiohttpClientMockResponse,
)

from .conftest import BASE, load_fixture

AGENT = "conversation.mistral_ai_conversation"


async def test_conversation_text_reply(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    aioclient_mock.post(f"{BASE}/chat/completions", text=load_fixture("chat_text.sse"))
    result = await conversation.async_converse(
        hass, "hoe warm is het?", None, None, "nl", agent_id=AGENT
    )
    assert result.response.response_type is intent.IntentResponseType.ACTION_DONE
    assert result.response.speech["plain"]["speech"] == "Het is 21 graden in de woonkamer."


async def test_conversation_rate_limit_is_spoken(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    aioclient_mock.post(
        f"{BASE}/chat/completions", status=429, headers={"Retry-After": "0"}
    )
    result = await conversation.async_converse(
        hass, "hallo", None, None, "nl", agent_id=AGENT
    )
    assert result.response.response_type is intent.IntentResponseType.ERROR
    assert (
        result.response.speech["plain"]["speech"]
        == "Mistral weigerde het verzoek vanwege een limiet. Blijft dit gebeuren, controleer dan je Mistral-abonnement."
    )


async def test_tts_batch_returns_mp3(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    aioclient_mock.post(f"{BASE}/audio/speech", text=load_fixture("tts_batch.json"))
    # Call the entity directly: HA's own TTS layer would re-encode with FFmpeg.
    entity = tts.get_engine_instance(hass, hass.states.async_entity_ids("tts")[0])
    assert entity is not None
    extension, data = await entity.async_get_tts_audio(
        "Test.", "en", {"voice": "en_paul_neutral"}
    )
    assert extension == "mp3"
    assert data.startswith(b"ID3")
    assert aioclient_mock.mock_calls[-1][2] == {
        "model": "voxtral-mini-tts-3-0",
        "input": "Test.",
        "voice_id": "en_paul_neutral",
        "response_format": "mp3",
    }


async def test_tts_sends_the_chosen_model(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    hass.config_entries.async_update_entry(
        setup_integration, options={"tts_model": "voxtral-mini-tts-3-1"}
    )
    await hass.async_block_till_done()
    entity = tts.get_engine_instance(hass, hass.states.async_entity_ids("tts")[0])
    assert entity is not None
    aioclient_mock.post(f"{BASE}/audio/speech", text=load_fixture("tts_batch.json"))
    await entity.async_get_tts_audio("Test.", "en", {"voice": "en_paul_neutral"})
    assert aioclient_mock.mock_calls[-1][2]["model"] == "voxtral-mini-tts-3-1"

    aioclient_mock.clear_requests()
    aioclient_mock.post(f"{BASE}/audio/speech", text=load_fixture("tts_stream.sse"))

    async def message():
        yield "Dit is de eerste zin van het antwoord."

    response = await entity.async_stream_tts_audio(
        tts.TTSAudioRequest(language="nl", options={}, message_gen=message())
    )
    assert b"".join([chunk async for chunk in response.data_gen]).startswith(b"RIFF")
    assert aioclient_mock.mock_calls[-1][2]["model"] == "voxtral-mini-tts-3-1"


async def test_tts_error_log_names_the_model(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
    caplog: pytest.LogCaptureFixture,
) -> None:
    aioclient_mock.post(
        f"{BASE}/audio/speech", status=400, text='{"message": "Invalid model"}'
    )
    entity = tts.get_engine_instance(hass, hass.states.async_entity_ids("tts")[0])
    assert entity is not None
    with pytest.raises(HomeAssistantError):
        await entity.async_get_tts_audio("Test.", "en", {"voice": "en_paul_neutral"})
    assert "(model=voxtral-mini-tts-3-0 voice=en_paul_neutral)" in caplog.text


@pytest.mark.parametrize("language", ["nl", ""])
async def test_stt_transcribes(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
    language: str,
) -> None:
    aioclient_mock.post(
        f"{BASE}/audio/transcriptions", text=load_fixture("transcription.json")
    )
    engine = stt.async_get_speech_to_text_engine(
        hass, hass.states.async_entity_ids("stt")[0]
    )
    assert engine is not None
    meta = stt.SpeechMetadata(
        language=language,
        format=stt.AudioFormats.WAV,
        codec=stt.AudioCodecs.PCM,
        bit_rate=stt.AudioBitRates.BITRATE_16,
        sample_rate=stt.AudioSampleRates.SAMPLERATE_16000,
        channel=stt.AudioChannels.CHANNEL_MONO,
    )

    async def audio():
        yield bytes(320)

    result = await engine.async_process_audio_stream(meta, audio())
    assert result.result is stt.SpeechResultState.SUCCESS
    assert result.text == "doe de keukenlamp aan"
    form = aioclient_mock.mock_calls[-1][2]
    fields = {options["name"]: value for options, _, value in form._fields}
    assert fields["model"] == "voxtral-mini-transcribe-3-0"
    if language:
        assert fields["language"] == language
    else:
        assert "language" not in fields
    assert "timestamp_granularities" not in fields
    with wave.open(io.BytesIO(fields["file"]), "rb") as audio_file:
        assert audio_file.getparams()[:3] == (1, 2, 16000)
        assert audio_file.readframes(160) == bytes(320)


async def _transcribe(hass: HomeAssistant) -> stt.SpeechResult:
    """Send 10 ms of Dutch silence through the STT entity."""
    engine = stt.async_get_speech_to_text_engine(
        hass, hass.states.async_entity_ids("stt")[0]
    )
    assert engine is not None
    meta = stt.SpeechMetadata(
        language="nl",
        format=stt.AudioFormats.WAV,
        codec=stt.AudioCodecs.PCM,
        bit_rate=stt.AudioBitRates.BITRATE_16,
        sample_rate=stt.AudioSampleRates.SAMPLERATE_16000,
        channel=stt.AudioChannels.CHANNEL_MONO,
    )

    async def audio():
        yield bytes(320)

    return await engine.async_process_audio_stream(meta, audio())


async def test_stt_sends_the_chosen_model(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    hass.config_entries.async_update_entry(
        setup_integration, options={"stt_model": "voxtral-small-transcribe-3-0"}
    )
    await hass.async_block_till_done()
    aioclient_mock.post(
        f"{BASE}/audio/transcriptions", text=load_fixture("transcription.json")
    )
    result = await _transcribe(hass)
    assert result.result is stt.SpeechResultState.SUCCESS
    form = aioclient_mock.mock_calls[-1][2]
    fields = {options["name"]: value for options, _, value in form._fields}
    assert fields["model"] == "voxtral-small-transcribe-3-0"


async def test_stt_error_log_names_the_model(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A model the account or region does not offer fails with its name logged."""
    aioclient_mock.post(
        f"{BASE}/audio/transcriptions", status=400, text='{"message": "Invalid model"}'
    )
    result = await _transcribe(hass)
    assert result.result is stt.SpeechResultState.ERROR
    assert "(model=voxtral-mini-transcribe-3-0)" in caplog.text


def _sequence(*bodies: str):
    """side_effect for aioclient_mock: return *bodies* one per request."""
    queue = list(bodies)

    async def respond(method, url, data):
        return AiohttpClientMockResponse(method, url, text=queue.pop(0))

    return respond


async def test_conversation_tool_call_then_reply(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    """A tool call round (HA runs the tool) followed by the spoken reply."""
    hass.config_entries.async_update_entry(
        mock_config_entry, options={"llm_hass_api": ["assist"]}
    )
    assert await async_setup_component(hass, "homeassistant", {})
    assert await async_setup_component(hass, "intent", {})
    aioclient_mock.get(f"{BASE}/models", text=load_fixture("models.json"))
    aioclient_mock.get(
        "https://api.mistral.ai/v2/audio/voices", text=load_fixture("voices.json")
    )
    assert await hass.config_entries.async_setup(mock_config_entry.entry_id)
    await hass.async_block_till_done()
    aioclient_mock.post(
        f"{BASE}/chat/completions",
        side_effect=_sequence(
            load_fixture("chat_tool_call.sse"), load_fixture("chat_text.sse")
        ),
    )
    result = await conversation.async_converse(
        hass, "doe de keukenlamp aan", None, None, "nl", agent_id=AGENT
    )
    assert result.response.speech["plain"]["speech"] == "Het is 21 graden in de woonkamer."
    second_payload = aioclient_mock.mock_calls[-1][2]
    roles = [m["role"] for m in second_payload["messages"]]
    assert roles[-2:] == ["assistant", "tool"]


async def test_conversation_replays_the_reasoning_of_the_previous_turn(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    """A thinking model's reasoning is not spoken, but Mistral gets it back (#93)."""

    def frame(delta: dict) -> str:
        payload = {"choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
        return f"data: {json.dumps(payload)}\n\n"

    thinking = {
        "type": "thinking",
        "thinking": [{"type": "text", "text": "Ich denke nach"}],
    }
    reasoning_reply = (
        frame({"content": [thinking]})
        + frame({"content": [{"type": "text", "text": "Heute ist "}]})
        + frame({"content": "es sonnig."})
        + "data: [DONE]\n\n"
    )
    aioclient_mock.post(
        f"{BASE}/chat/completions",
        side_effect=_sequence(reasoning_reply, load_fixture("chat_text.sse")),
    )
    first = await conversation.async_converse(
        hass, "wie ist heute das wetter", None, None, "nl", agent_id=AGENT
    )
    assert first.response.speech["plain"]["speech"] == "Heute ist es sonnig."
    await conversation.async_converse(
        hass, "und morgen?", first.conversation_id, None, "nl", agent_id=AGENT
    )
    messages = aioclient_mock.mock_calls[-1][2]["messages"]
    assistant = [m["content"] for m in messages if m["role"] == "assistant"]
    assert assistant == [
        [
            {**thinking, "closed": True},
            {"type": "text", "text": "Heute ist es sonnig."},
        ]
    ]


async def test_conversation_model_requested_web_search(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    """The model calls web_search; the result is fed back for the final reply."""
    hass.config_entries.async_update_entry(
        mock_config_entry,
        options={"model": "mistral-small-latest", "web_search": True},
    )
    assert await async_setup_component(hass, "homeassistant", {})
    aioclient_mock.get(f"{BASE}/models", text=load_fixture("models.json"))
    aioclient_mock.get(
        "https://api.mistral.ai/v2/audio/voices", text=load_fixture("voices.json")
    )
    assert await hass.config_entries.async_setup(mock_config_entry.entry_id)
    await hass.async_block_till_done()
    search_call = load_fixture("chat_tool_call.sse").replace(
        '"name":"HassTurnOn","arguments":"{\\"name\\": \\"keukenlamp\\"}"',
        '"name":"web_search","arguments":"{\\"query\\": \\"weer morgen Amsterdam\\"}"',
    )
    aioclient_mock.post(
        f"{BASE}/chat/completions",
        side_effect=_sequence(search_call, load_fixture("chat_text.sse")),
    )
    aioclient_mock.post(
        f"{BASE}/conversations", text=load_fixture("conversation_web_search.json")
    )
    result = await conversation.async_converse(
        hass, "wat voor weer wordt het morgen?", None, None, "nl", agent_id=AGENT
    )
    assert result.response.speech["plain"]["speech"] == "Het is 21 graden in de woonkamer."
    final_payload = aioclient_mock.mock_calls[-1][2]
    assert "Morgen wordt het 18 graden" in final_payload["messages"][-1]["content"]

    # The web text reaches the model only as tool output, with its call.
    messages = final_payload["messages"]
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "tool"]
    assert messages[1]["content"] == "wat voor weer wordt het morgen?"
    call = messages[2]["tool_calls"][0]
    assert call["function"]["name"] == "web_search"
    assert json.loads(call["function"]["arguments"]) == {"query": "weer morgen Amsterdam"}
    assert messages[3]["tool_call_id"] == call["id"]
    assert messages[3]["name"] == "web_search"

    # The chat log records the search as an external call with its result.
    with (
        chat_session.async_get_chat_session(hass, result.conversation_id) as session,
        conversation.async_get_chat_log(hass, session) as chat_log,
    ):
        content = list(chat_log.content)
    assert [c.role for c in content] == [
        "system", "user", "assistant", "tool_result", "assistant",
    ]
    (search,) = content[2].tool_calls
    assert (search.tool_name, search.external) == ("web_search", True)
    assert content[3].tool_call_id == search.id
    assert content[3].tool_name == "web_search"

    # A follow-up replays the search as tool output too.
    aioclient_mock.clear_requests()
    aioclient_mock.post(f"{BASE}/chat/completions", text=load_fixture("chat_text.sse"))
    await conversation.async_converse(
        hass, "en overmorgen?", result.conversation_id, None, "nl", agent_id=AGENT
    )
    follow_up = aioclient_mock.mock_calls[-1][2]["messages"]
    assert [m["role"] for m in follow_up] == [
        "system", "user", "assistant", "tool", "assistant", "user",
    ]
    assert follow_up[3] == messages[3]


async def test_tts_stream_returns_wav(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    aioclient_mock.post(f"{BASE}/audio/speech", text=load_fixture("tts_stream.sse"))
    entity = tts.get_engine_instance(hass, hass.states.async_entity_ids("tts")[0])
    assert entity is not None

    async def message():
        yield "Dit is de eerste zin van het antwoord."

    response = await entity.async_stream_tts_audio(
        tts.TTSAudioRequest(language="nl", options={}, message_gen=message())
    )
    audio = b"".join([chunk async for chunk in response.data_gen])
    assert response.extension == "wav"
    assert audio.startswith(b"RIFF")
    assert len(audio) == 44 + 480
    assert aioclient_mock.mock_calls[-1][2] == {
        "model": "voxtral-mini-tts-3-0",
        "input": "Dit is de eerste zin van het antwoord.",
        "voice_id": "en_paul_neutral",
        "response_format": "wav",
        "stream": True,
    }


async def test_ai_task_text(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    aioclient_mock.post(f"{BASE}/chat/completions", text=load_fixture("chat_text.sse"))
    result = await ai_task.async_generate_data(
        hass,
        task_name="test",
        entity_id=hass.states.async_entity_ids("ai_task")[0],
        instructions="Hoe warm is het?",
    )
    assert result.data == "Het is 21 graden in de woonkamer."


async def test_ai_task_structured(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    body = load_fixture("chat_text.sse").replace(
        "Het is 21 graden", '{\\"room\\": \\"Keuken\\", \\"temperature\\": 21'
    ).replace(" in de woonkamer.", "}")
    aioclient_mock.post(f"{BASE}/chat/completions", text=body)
    result = await ai_task.async_generate_data(
        hass,
        task_name="test structure",
        entity_id=hass.states.async_entity_ids("ai_task")[0],
        instructions="Geef een kamer.",
        structure=vol.Schema(
            {
                vol.Required("room"): selector.TextSelector(),
                vol.Required("temperature"): selector.NumberSelector(),
            }
        ),
    )
    assert result.data == {"room": "Keuken", "temperature": 21}
    payload = aioclient_mock.mock_calls[-1][2]
    assert payload["response_format"]["type"] == "json_schema"


async def test_refresh_voices_button(
    hass: HomeAssistant, setup_integration: MockConfigEntry
) -> None:
    button_id = hass.states.async_entity_ids("button")[0]
    await hass.services.async_call(
        "button", "press", {"entity_id": button_id}, blocking=True
    )
