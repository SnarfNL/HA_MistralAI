"""Config flow, reauth and options flow on real HA (100 % coverage gate)."""
from __future__ import annotations

from unittest.mock import patch

import pytest
from homeassistant import config_entries
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType, InvalidData
from pytest_homeassistant_custom_component.common import MockConfigEntry
from pytest_homeassistant_custom_component.test_util.aiohttp import (
    AiohttpClientMocker,
)

from custom_components.mistral_conversation.const import DOMAIN

from .conftest import API_KEY, BASE, load_fixture


async def test_user_step_creates_entry(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> None:
    aioclient_mock.get(f"{BASE}/models", json={"data": []})
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    assert result["type"] is FlowResultType.FORM
    with patch(
        "custom_components.mistral_conversation.async_setup_entry", return_value=True
    ):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"], {"api_key": API_KEY}
        )
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["data"] == {"api_key": API_KEY}


@pytest.mark.parametrize(
    ("mock_kwargs", "error"),
    [
        ({"status": 401}, "invalid_auth"),
        ({"status": 500}, "cannot_connect"),
        ({"exc": TimeoutError()}, "cannot_connect"),
    ],
)
async def test_user_step_errors(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    mock_kwargs: dict,
    error: str,
) -> None:
    aioclient_mock.get(f"{BASE}/models", **mock_kwargs)
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {"api_key": "sk-bad"}
    )
    assert result["type"] is FlowResultType.FORM
    assert result["errors"] == {"base": error}


async def test_user_step_unexpected_error(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> None:
    aioclient_mock.get(f"{BASE}/models", exc=ValueError("boom"))
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {"api_key": "sk-bad"}
    )
    assert result["errors"] == {"base": "unknown"}


async def test_user_step_already_configured(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    aioclient_mock.get(f"{BASE}/models", json={"data": []})
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {"api_key": API_KEY}
    )
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "already_configured"


async def test_reauth_updates_key(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    aioclient_mock.post(f"{BASE}/chat/completions", json={})
    entry = setup_integration
    result = await entry.start_reauth_flow(hass)
    assert result["step_id"] == "reauth_confirm"
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {"api_key": "sk-new"}
    )
    await hass.async_block_till_done()
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reauth_successful"
    assert entry.data["api_key"] == "sk-new"


async def test_reauth_invalid_key_shows_error(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    entry = setup_integration
    aioclient_mock.clear_requests()
    aioclient_mock.get(f"{BASE}/models", status=401)
    result = await entry.start_reauth_flow(hass)
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {"api_key": "sk-bad"}
    )
    assert result["errors"] == {"base": "invalid_auth"}
    assert entry.data["api_key"] == API_KEY


async def test_options_flow_saves(
    hass: HomeAssistant, setup_integration: MockConfigEntry
) -> None:
    entry = setup_integration
    result = await _options(
        hass,
        entry,
        "ministral-3b-latest",
        {"llm_hass_api": [], "temperature": 0.3},
    )
    await hass.async_block_till_done()
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert entry.options["model"] == "ministral-3b-latest"
    assert entry.options["temperature"] == 0.3
    assert "llm_hass_api" not in entry.options


# ---------------------------------------------------------------------------
# Reconfigure (MA-14): change the API key without removing the integration
# ---------------------------------------------------------------------------


async def _start_reconfigure(hass: HomeAssistant, entry: MockConfigEntry):
    return await hass.config_entries.flow.async_init(
        DOMAIN,
        context={
            "source": config_entries.SOURCE_RECONFIGURE,
            "entry_id": entry.entry_id,
        },
    )


async def test_reconfigure_changes_key(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    aioclient_mock.post(f"{BASE}/chat/completions", json={})
    entry = setup_integration
    result = await _start_reconfigure(hass, entry)
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "reconfigure"
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {"api_key": "sk-new"}
    )
    await hass.async_block_till_done()
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reconfigure_successful"
    assert entry.data["api_key"] == "sk-new"


async def test_reconfigure_invalid_key_shows_error(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    entry = setup_integration
    aioclient_mock.clear_requests()
    aioclient_mock.get(f"{BASE}/models", status=401)
    result = await _start_reconfigure(hass, entry)
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {"api_key": "sk-bad"}
    )
    assert result["errors"] == {"base": "invalid_auth"}
    assert entry.data["api_key"] == API_KEY


async def test_reconfigure_cannot_connect_keeps_old_key(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    entry = setup_integration
    aioclient_mock.clear_requests()
    aioclient_mock.get(f"{BASE}/models", exc=TimeoutError())
    result = await _start_reconfigure(hass, entry)
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {"api_key": "sk-new"}
    )
    assert result["errors"] == {"base": "cannot_connect"}
    assert entry.data["api_key"] == API_KEY


# ---------------------------------------------------------------------------
# Options in two steps; web search follows the model (MA-30)
# ---------------------------------------------------------------------------


async def _options(
    hass: HomeAssistant,
    entry: MockConfigEntry,
    model: str,
    settings: dict | None = None,
    stt_model: str | None = None,
    tts_model: str | None = None,
):
    result = await hass.config_entries.options.async_init(entry.entry_id)
    assert result["step_id"] == "init"
    assert _fields(result) == {"model", "stt_model", "tts_model"}
    models = {"model": model}
    if stt_model is not None:
        models["stt_model"] = stt_model
    if tts_model is not None:
        models["tts_model"] = tts_model
    result = await hass.config_entries.options.async_configure(
        result["flow_id"], models
    )
    assert result["step_id"] == "settings"
    if settings is None:
        return result
    return await hass.config_entries.options.async_configure(
        result["flow_id"], settings
    )


def _fields(result) -> set[str]:
    return {str(key) for key in result["data_schema"].schema}


def _default(result, name: str):
    for key in result["data_schema"].schema:
        if str(key) == name:
            return key.default()
    raise KeyError(name)


WEB_FIELDS = {"web_search", "web_search_mode", "web_search_trigger"}


async def _set_options(hass: HomeAssistant, entry: MockConfigEntry, **options) -> None:
    hass.config_entries.async_update_entry(entry, options=options)
    await hass.async_block_till_done()


async def test_unsupported_model_hides_web_search(
    hass: HomeAssistant, setup_integration: MockConfigEntry
) -> None:
    result = await _options(hass, setup_integration, "ministral-14b-latest")
    assert not WEB_FIELDS & _fields(result)
    assert {"prompt", "temperature", "max_tokens", "tts_mode"} <= _fields(result)


async def test_supported_model_shows_web_search(
    hass: HomeAssistant, setup_integration: MockConfigEntry
) -> None:
    result = await _options(hass, setup_integration, "mistral-small-latest")
    assert WEB_FIELDS <= _fields(result)


async def test_unsupported_model_saves_web_search_off(
    hass: HomeAssistant, setup_integration: MockConfigEntry
) -> None:
    entry = setup_integration
    await _set_options(hass, entry, model="mistral-small-latest", web_search=True)
    result = await _options(hass, entry, "ministral-14b-latest", {})
    await hass.async_block_till_done()
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert entry.options["web_search"] is False
    assert entry.options["model"] == "ministral-14b-latest"


async def test_unsupported_model_keeps_mode_and_trigger(
    hass: HomeAssistant, setup_integration: MockConfigEntry
) -> None:
    entry = setup_integration
    await _set_options(
        hass,
        entry,
        model="mistral-small-latest",
        web_search=True,
        web_search_mode="always",
        web_search_trigger="zoek op",
    )
    await _options(hass, entry, "ministral-14b-latest", {})
    await hass.async_block_till_done()
    assert entry.options["web_search_mode"] == "always"
    assert entry.options["web_search_trigger"] == "zoek op"


async def test_switch_to_supported_model_turns_web_search_on(
    hass: HomeAssistant, setup_integration: MockConfigEntry
) -> None:
    entry = setup_integration
    await _set_options(hass, entry, model="ministral-14b-latest", web_search=False)
    result = await _options(hass, entry, "mistral-small-latest")
    assert _default(result, "web_search") is True


async def test_first_options_with_supported_model_turn_web_search_on(
    hass: HomeAssistant, setup_integration: MockConfigEntry
) -> None:
    result = await _options(hass, setup_integration, "mistral-large-latest")
    assert _default(result, "web_search") is True


async def test_manual_off_on_supported_model_is_kept(
    hass: HomeAssistant, setup_integration: MockConfigEntry
) -> None:
    entry = setup_integration
    await _set_options(hass, entry, model="mistral-small-latest", web_search=False)
    result = await _options(hass, entry, "mistral-large-latest")
    assert _default(result, "web_search") is False


MINI_STT = "voxtral-mini-transcribe-3-0"
SMALL_STT = "voxtral-small-transcribe-3-0"


async def test_stt_model_defaults_to_mini(
    hass: HomeAssistant, setup_integration: MockConfigEntry
) -> None:
    result = await hass.config_entries.options.async_init(setup_integration.entry_id)
    assert _default(result, "stt_model") == MINI_STT


async def test_stt_model_default_follows_saved_option(
    hass: HomeAssistant, setup_integration: MockConfigEntry
) -> None:
    await _set_options(hass, setup_integration, stt_model=SMALL_STT)
    result = await hass.config_entries.options.async_init(setup_integration.entry_id)
    assert _default(result, "stt_model") == SMALL_STT


async def test_stt_model_is_saved_with_the_chat_model(
    hass: HomeAssistant, setup_integration: MockConfigEntry
) -> None:
    entry = setup_integration
    result = await _options(hass, entry, "ministral-14b-latest", {}, SMALL_STT)
    await hass.async_block_till_done()
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert entry.options["stt_model"] == SMALL_STT
    assert entry.options["model"] == "ministral-14b-latest"


async def test_stt_model_untouched_keeps_the_saved_one(
    hass: HomeAssistant, setup_integration: MockConfigEntry
) -> None:
    entry = setup_integration
    await _set_options(hass, entry, stt_model=SMALL_STT)
    await _options(hass, entry, "ministral-8b-latest", {})
    await hass.async_block_till_done()
    assert entry.options["stt_model"] == SMALL_STT


async def test_unknown_stt_model_is_refused(
    hass: HomeAssistant, setup_integration: MockConfigEntry
) -> None:
    result = await hass.config_entries.options.async_init(setup_integration.entry_id)
    with pytest.raises(InvalidData):
        await hass.config_entries.options.async_configure(
            result["flow_id"],
            {"model": "ministral-8b-latest", "stt_model": "voxtral-mini-2602"},
        )


# ---------------------------------------------------------------------------
# Model dropdowns from the account's model list (GET /v1/models)
# ---------------------------------------------------------------------------

# Our models first, in CHAT_MODELS order, then the others by name. Not shown:
# the deprecated Mistral Medium, a model without tool use, an embedding model.
ACCOUNT_CHAT_MODELS = [
    "ministral-8b-latest",
    "ministral-3b-latest",
    "ministral-14b-latest",
    "mistral-5-nano",
    "mistral-small-latest",
    "mistral-5-flash",
    "mistral-large-latest",
    "glm-5-4",
]
# Not shown: the realtime model and the deprecated Voxtral 2.
ACCOUNT_STT_MODELS = [
    "voxtral-mini-transcribe-3-0",
    "voxtral-small-transcribe-3-0",
    "voxtral-mini-transcribe-3-1",
    "voxtral-small-transcribe-3-1",
]
ACCOUNT_TTS_MODELS = ["voxtral-mini-tts-3-0", "voxtral-mini-tts-3-1"]


def _mock_account_models(aioclient_mock: AiohttpClientMocker, base: str = BASE) -> None:
    """A current account: Mistral 5, Voxtral 3 and 3.1, deprecated models."""
    aioclient_mock.clear_requests()
    aioclient_mock.get(f"{base}/models", text=load_fixture("models_account.json"))
    aioclient_mock.get(
        base.removesuffix("/v1") + "/v2/audio/voices", text=load_fixture("voices.json")
    )


def _choices(result, name: str) -> list[str]:
    for key, value in result["data_schema"].schema.items():
        if str(key) == name:
            return value.config["options"]
    raise KeyError(name)


async def test_model_dropdowns_list_the_account_models(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    """Each model once, ours first; deprecated, realtime and other kinds left out."""
    _mock_account_models(aioclient_mock)
    aioclient_mock.mock_calls.clear()
    result = await hass.config_entries.options.async_init(setup_integration.entry_id)
    assert _choices(result, "model") == ACCOUNT_CHAT_MODELS
    assert _choices(result, "stt_model") == ACCOUNT_STT_MODELS
    assert _choices(result, "tts_model") == ACCOUNT_TTS_MODELS
    assert _urls(aioclient_mock) == [f"{BASE}/models"]


async def test_model_dropdowns_use_a_fresh_list(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    """A model Mistral adds shows up without a restart, and is remembered."""
    new = {
        "id": "mistral-6-mini",
        "aliases": ["mistral-6-0-mini"],
        "capabilities": {"completion_chat": True, "function_calling": True},
    }
    aioclient_mock.clear_requests()
    aioclient_mock.get(f"{BASE}/models", json={"data": [new]})
    result = await hass.config_entries.options.async_init(setup_integration.entry_id)
    assert _choices(result, "model") == ["mistral-6-mini", "ministral-8b-latest"]
    assert setup_integration.runtime_data.models == [new]


async def test_model_dropdowns_keep_the_last_list_when_mistral_fails(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    _mock_account_models(aioclient_mock)
    result = await hass.config_entries.options.async_init(setup_integration.entry_id)
    hass.config_entries.options.async_abort(result["flow_id"])
    aioclient_mock.clear_requests()
    aioclient_mock.get(f"{BASE}/models", status=500)
    result = await hass.config_entries.options.async_init(setup_integration.entry_id)
    assert _choices(result, "model") == ACCOUNT_CHAT_MODELS
    assert _choices(result, "stt_model") == ACCOUNT_STT_MODELS


async def test_model_dropdowns_fall_back_to_the_built_in_lists(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    from custom_components.mistral_conversation.const import (
        CHAT_MODELS,
        STT_MODELS,
        TTS_MODELS,
    )

    setup_integration.runtime_data.models = None
    aioclient_mock.clear_requests()
    aioclient_mock.get(f"{BASE}/models", exc=TimeoutError())
    result = await hass.config_entries.options.async_init(setup_integration.entry_id)
    assert _choices(result, "model") == CHAT_MODELS
    assert _choices(result, "stt_model") == STT_MODELS
    assert _choices(result, "tts_model") == TTS_MODELS


async def test_empty_model_list_falls_back_to_the_built_in_lists(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    from custom_components.mistral_conversation.const import CHAT_MODELS

    setup_integration.runtime_data.models = None
    aioclient_mock.clear_requests()
    aioclient_mock.get(f"{BASE}/models", json={"data": []})
    result = await hass.config_entries.options.async_init(setup_integration.entry_id)
    assert _choices(result, "model") == CHAT_MODELS


async def test_model_dropdowns_of_an_unloaded_entry_send_nothing(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    from custom_components.mistral_conversation.const import STT_MODELS

    result = await hass.config_entries.options.async_init(mock_config_entry.entry_id)
    assert _choices(result, "stt_model") == STT_MODELS
    assert aioclient_mock.call_count == 0


async def test_deprecated_current_model_stays_selectable(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    """Mistral Medium is deprecated: not offered, but kept for whoever uses it."""
    entry = setup_integration
    _mock_account_models(aioclient_mock)
    await _set_options(hass, entry, model="mistral-medium-latest")
    result = await hass.config_entries.options.async_init(entry.entry_id)
    assert _choices(result, "model") == [*ACCOUNT_CHAT_MODELS, "mistral-medium-latest"]
    assert _default(result, "model") == "mistral-medium-latest"
    result = await hass.config_entries.options.async_configure(result["flow_id"], {})
    assert result["step_id"] == "settings"
    assert WEB_FIELDS <= _fields(result)


async def test_account_model_without_our_label_can_be_saved(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    entry = setup_integration
    _mock_account_models(aioclient_mock)
    result = await _options(hass, entry, "glm-5-4")
    assert not WEB_FIELDS & _fields(result)
    await hass.config_entries.options.async_configure(result["flow_id"], {})
    await hass.async_block_till_done()
    assert entry.options["model"] == "glm-5-4"


async def test_mistral_5_offers_web_search(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    _mock_account_models(aioclient_mock)
    for model in ("mistral-5-nano", "mistral-5-flash"):
        result = await _options(hass, setup_integration, model)
        assert WEB_FIELDS <= _fields(result), model
        hass.config_entries.options.async_abort(result["flow_id"])


async def test_realtime_stt_model_is_refused(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    _mock_account_models(aioclient_mock)
    result = await hass.config_entries.options.async_init(setup_integration.entry_id)
    with pytest.raises(InvalidData):
        await hass.config_entries.options.async_configure(
            result["flow_id"], {"stt_model": "voxtral-mini-transcribe-realtime-3-1"}
        )


async def test_model_dropdowns_ask_the_entrys_region(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> None:
    entry = await _setup_eu_entry(hass, aioclient_mock)
    _mock_account_models(aioclient_mock, EU)
    aioclient_mock.mock_calls.clear()
    result = await hass.config_entries.options.async_init(entry.entry_id)
    assert _choices(result, "model") == ACCOUNT_CHAT_MODELS
    assert _urls(aioclient_mock) == [f"{EU}/models"]


MINI_TTS = "voxtral-mini-tts-3-0"
TTS_31 = "voxtral-mini-tts-3-1"


async def test_tts_model_defaults_to_mini_tts_3(
    hass: HomeAssistant, setup_integration: MockConfigEntry
) -> None:
    result = await hass.config_entries.options.async_init(setup_integration.entry_id)
    assert _default(result, "tts_model") == MINI_TTS


async def test_tts_model_is_saved_and_shown_again(
    hass: HomeAssistant, setup_integration: MockConfigEntry
) -> None:
    entry = setup_integration
    result = await _options(hass, entry, "ministral-8b-latest", {}, tts_model=TTS_31)
    await hass.async_block_till_done()
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert entry.options["tts_model"] == TTS_31
    result = await hass.config_entries.options.async_init(entry.entry_id)
    assert _default(result, "tts_model") == TTS_31


async def test_tts_model_untouched_keeps_the_saved_one(
    hass: HomeAssistant, setup_integration: MockConfigEntry
) -> None:
    entry = setup_integration
    await _set_options(hass, entry, tts_model=TTS_31)
    await _options(hass, entry, "ministral-8b-latest", {})
    await hass.async_block_till_done()
    assert entry.options["tts_model"] == TTS_31


async def test_reconfigure_reloads_once(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    """One reload: a second one would repeat the key check, which a free-tier
    key can fail with a rate limit right after a successful reconfigure."""
    aioclient_mock.post(f"{BASE}/chat/completions", json={})
    entry = setup_integration
    aioclient_mock.mock_calls.clear()
    result = await _start_reconfigure(hass, entry)
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {"api_key": "sk-new"}
    )
    await hass.async_block_till_done()
    assert result["reason"] == "reconfigure_successful"
    model_calls = [c for c in aioclient_mock.mock_calls if str(c[1]).endswith("/models")]
    # New key check + one reload (key check + background model check).
    assert len(model_calls) == 3
    assert entry.state is config_entries.ConfigEntryState.LOADED


async def test_reconfigure_not_loaded_entry_reloads(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    """An entry that failed to set up gets the new key and one setup attempt."""
    from homeassistant.setup import async_setup_component

    assert await async_setup_component(hass, "homeassistant", {})
    aioclient_mock.get(f"{BASE}/models", text='{"data": []}')
    aioclient_mock.get(
        "https://api.mistral.ai/v2/audio/voices",
        json={"data": [], "next_page_token": None},
    )
    result = await _start_reconfigure(hass, mock_config_entry)
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {"api_key": "sk-new"}
    )
    await hass.async_block_till_done()
    assert result["reason"] == "reconfigure_successful"
    assert mock_config_entry.data["api_key"] == "sk-new"


async def test_tts_gain_defaults_to_zero(
    hass: HomeAssistant, setup_integration: MockConfigEntry
) -> None:
    result = await _options(hass, setup_integration, "ministral-8b-latest")
    assert "tts_gain_db" in _fields(result)
    assert _default(result, "tts_gain_db") == 0


async def test_tts_gain_is_saved(
    hass: HomeAssistant, setup_integration: MockConfigEntry
) -> None:
    entry = setup_integration
    result = await _options(
        hass, entry, "ministral-8b-latest", {"tts_gain_db": 6, "temperature": 0.3}
    )
    await hass.async_block_till_done()
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert entry.options["tts_gain_db"] == 6


async def test_tts_gain_above_the_range_is_refused(
    hass: HomeAssistant, setup_integration: MockConfigEntry
) -> None:
    result = await _options(hass, setup_integration, "ministral-8b-latest")
    with pytest.raises(InvalidData):
        await hass.config_entries.options.async_configure(
            result["flow_id"], {"tts_gain_db": 13}
        )


# ---------------------------------------------------------------------------
# Regional inference (#84): the region sits next to the API key
# ---------------------------------------------------------------------------

EU = "https://api.eu.mistral.ai/v1"
# The whole global host, so a v2 call to it is caught as well as a v1 call.
GLOBAL_HOST = BASE.removesuffix("/v1") + "/"


def _mock_eu(aioclient_mock: AiohttpClientMocker) -> None:
    aioclient_mock.get(f"{EU}/models", text=load_fixture("models.json"))
    aioclient_mock.post(f"{EU}/chat/completions", json={})
    aioclient_mock.get(
        "https://api.eu.mistral.ai/v2/audio/voices", text=load_fixture("voices.json")
    )


def _urls(aioclient_mock: AiohttpClientMocker) -> list[str]:
    return [str(call[1]) for call in aioclient_mock.mock_calls]


def _region_key(result):
    return next(k for k in result["data_schema"].schema if str(k) == "api_region")


async def _setup_eu_entry(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> MockConfigEntry:
    from homeassistant.setup import async_setup_component

    assert await async_setup_component(hass, "homeassistant", {})
    _mock_eu(aioclient_mock)
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="Mistral AI Conversation",
        data={"api_key": API_KEY, "api_region": "eu"},
        options={},
        unique_id=DOMAIN,
    )
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    return entry


async def test_user_step_offers_the_region_defaulting_to_global(
    hass: HomeAssistant,
) -> None:
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    assert _fields(result) == {"api_key", "api_region"}
    assert _region_key(result).description == {"suggested_value": "global"}


async def test_user_step_stores_the_region_and_checks_that_host(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> None:
    aioclient_mock.get(f"{EU}/models", json={"data": []})
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    with patch(
        "custom_components.mistral_conversation.async_setup_entry", return_value=True
    ):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"], {"api_key": API_KEY, "api_region": "eu"}
        )
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["data"] == {"api_key": API_KEY, "api_region": "eu"}
    assert _urls(aioclient_mock) == [f"{EU}/models"]


async def test_user_step_without_a_region_is_global(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> None:
    aioclient_mock.get(f"{BASE}/models", json={"data": []})
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    with patch(
        "custom_components.mistral_conversation.async_setup_entry", return_value=True
    ):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"], {"api_key": API_KEY}
        )
    assert "api_region" not in result["data"]
    assert _urls(aioclient_mock) == [f"{BASE}/models"]


async def test_user_step_error_keeps_the_chosen_region(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> None:
    aioclient_mock.get(f"{EU}/models", status=401)
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {"api_key": "sk-bad", "api_region": "eu"}
    )
    assert result["errors"] == {"base": "invalid_auth"}
    assert _region_key(result).description == {"suggested_value": "eu"}


async def test_reconfigure_offers_the_current_region(
    hass: HomeAssistant, setup_integration: MockConfigEntry
) -> None:
    result = await _start_reconfigure(hass, setup_integration)
    assert _fields(result) == {"api_key", "api_region"}
    assert _region_key(result).description == {"suggested_value": "global"}


async def test_reconfigure_changes_the_region_and_reloads_once(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    entry = setup_integration
    _mock_eu(aioclient_mock)
    aioclient_mock.mock_calls.clear()
    result = await _start_reconfigure(hass, entry)
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {"api_key": "sk-new", "api_region": "eu"}
    )
    await hass.async_block_till_done()
    assert result["reason"] == "reconfigure_successful"
    assert entry.data["api_region"] == "eu"
    assert entry.data["api_key"] == "sk-new"
    assert entry.state is config_entries.ConfigEntryState.LOADED
    assert entry.runtime_data.client.region == "eu"
    urls = _urls(aioclient_mock)
    assert not [u for u in urls if u.startswith(GLOBAL_HOST)]  # nothing went to global
    # New key check + one reload (key check + background model check).
    assert len([u for u in urls if u == f"{EU}/models"]) == 3


async def test_reconfigure_without_a_region_keeps_the_current_one(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> None:
    entry = await _setup_eu_entry(hass, aioclient_mock)
    result = await _start_reconfigure(hass, entry)
    assert _region_key(result).description == {"suggested_value": "eu"}
    aioclient_mock.mock_calls.clear()
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {"api_key": "sk-new"}
    )
    await hass.async_block_till_done()
    assert result["reason"] == "reconfigure_successful"
    assert entry.data["api_region"] == "eu"
    assert not [u for u in _urls(aioclient_mock) if u.startswith(GLOBAL_HOST)]


async def test_reauth_checks_the_key_on_the_entrys_region(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> None:
    entry = await _setup_eu_entry(hass, aioclient_mock)
    aioclient_mock.mock_calls.clear()
    result = await entry.start_reauth_flow(hass)
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {"api_key": "sk-new"}
    )
    await hass.async_block_till_done()
    assert result["reason"] == "reauth_successful"
    assert entry.data == {"api_key": "sk-new", "api_region": "eu"}
    assert not [u for u in _urls(aioclient_mock) if u.startswith(GLOBAL_HOST)]


async def test_regional_endpoint_hides_web_search_in_the_options(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> None:
    entry = await _setup_eu_entry(hass, aioclient_mock)
    result = await _options(hass, entry, "mistral-small-latest")
    assert not WEB_FIELDS & _fields(result)
    result = await hass.config_entries.options.async_configure(
        result["flow_id"], {"temperature": 0.3}
    )
    await hass.async_block_till_done()
    assert result["data"]["web_search"] is False


# ---------------------------------------------------------------------------
# No API access: /models accepts the key, a test request gets a 429
# ---------------------------------------------------------------------------

NO_API_ACCESS_BODY = {
    "object": "error",
    "message": "Rate limit exceeded",
    "type": "rate_limited",
    "param": None,
    "code": "1300",
    "raw_status_code": 429,
}


def _mock_no_api_access(aioclient_mock: AiohttpClientMocker, base: str = BASE) -> None:
    aioclient_mock.clear_requests()
    aioclient_mock.get(f"{base}/models", text=load_fixture("models.json"))
    aioclient_mock.post(
        f"{base}/chat/completions", status=429, json=NO_API_ACCESS_BODY
    )


async def test_user_step_shows_no_api_access(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> None:
    _mock_no_api_access(aioclient_mock)
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {"api_key": "sk-no-access"}
    )
    assert result["type"] is FlowResultType.FORM
    assert result["errors"] == {"base": "no_api_access"}


async def test_reauth_shows_no_api_access(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    entry = setup_integration
    _mock_no_api_access(aioclient_mock)
    result = await entry.start_reauth_flow(hass)
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {"api_key": "sk-no-access"}
    )
    assert result["type"] is FlowResultType.FORM
    assert result["errors"] == {"base": "no_api_access"}
    assert entry.data["api_key"] == API_KEY


async def test_reconfigure_shows_no_api_access(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    entry = setup_integration
    _mock_no_api_access(aioclient_mock)
    result = await _start_reconfigure(hass, entry)
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {"api_key": "sk-no-access"}
    )
    assert result["type"] is FlowResultType.FORM
    assert result["errors"] == {"base": "no_api_access"}
    assert entry.data["api_key"] == API_KEY


async def test_no_api_access_is_checked_on_the_chosen_region(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> None:
    _mock_no_api_access(aioclient_mock, EU)
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": config_entries.SOURCE_USER}
    )
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {"api_key": "sk-no-access", "api_region": "eu"}
    )
    assert result["errors"] == {"base": "no_api_access"}
    assert _urls(aioclient_mock) == [f"{EU}/models", f"{EU}/chat/completions"]


# ---------------------------------------------------------------------------
# Free input for the AI model (MA-32)
# ---------------------------------------------------------------------------

FINE_TUNE = "ft:ministral-8b-latest:abc123:20261201:home"
CHAT_URL = f"{BASE}/chat/completions"


async def _choose_model(hass: HomeAssistant, entry: MockConfigEntry, model: str):
    """Submit step 1 with *model*, typed in or chosen."""
    result = await hass.config_entries.options.async_init(entry.entry_id)
    return await hass.config_entries.options.async_configure(
        result["flow_id"], {"model": model, "stt_model": "voxtral-small-transcribe-3-0"}
    )


async def test_unlisted_model_is_tested_and_saved(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    entry = setup_integration
    _mock_account_models(aioclient_mock)
    aioclient_mock.post(CHAT_URL, json={"choices": []})
    aioclient_mock.mock_calls.clear()
    result = await _choose_model(hass, entry, f" {FINE_TUNE} ")
    assert result["step_id"] == "settings"
    assert _urls(aioclient_mock) == [f"{BASE}/models", CHAT_URL]
    payload = aioclient_mock.mock_calls[-1][2]
    assert payload["model"] == FINE_TUNE
    assert payload["max_tokens"] == 1
    assert payload["tools"]

    await hass.config_entries.options.async_configure(result["flow_id"], {})
    await hass.async_block_till_done()
    assert entry.options["model"] == FINE_TUNE
    assert entry.options["unlisted_model"] == FINE_TUNE

    # Saving again with the same model needs no new test and keeps the mark.
    aioclient_mock.mock_calls.clear()
    result = await _choose_model(hass, entry, FINE_TUNE)
    assert _urls(aioclient_mock) == [f"{BASE}/models"]
    await hass.config_entries.options.async_configure(result["flow_id"], {})
    await hass.async_block_till_done()
    assert entry.options["unlisted_model"] == FINE_TUNE

    # A model from the list removes the mark.
    result = await _choose_model(hass, entry, "mistral-5-nano")
    await hass.config_entries.options.async_configure(result["flow_id"], {})
    await hass.async_block_till_done()
    assert "unlisted_model" not in entry.options


@pytest.mark.parametrize(
    ("response", "error"),
    [
        ({"status": 400}, "model_unknown"),
        ({"status": 404}, "model_unknown"),
        ({"status": 500}, "model_check_failed"),
        ({"status": 429, "headers": {"Retry-After": "0"}}, "model_check_failed"),
        ({"exc": TimeoutError}, "model_check_failed"),
    ],
)
async def test_refused_model_shows_an_error_and_can_be_corrected(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
    response: dict,
    error: str,
) -> None:
    entry = setup_integration
    _mock_account_models(aioclient_mock)
    aioclient_mock.post(CHAT_URL, **response)
    result = await _choose_model(hass, entry, "no-such-model")
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "init"
    assert result["errors"] == {"model": error}
    # What was filled in is still there.
    assert _default(result, "model") == "no-such-model"
    assert _default(result, "stt_model") == "voxtral-small-transcribe-3-0"

    result = await hass.config_entries.options.async_configure(
        result["flow_id"], {"model": "mistral-5-nano"}
    )
    assert result["step_id"] == "settings"


@pytest.mark.parametrize(
    ("model", "error"),
    [("voxtral-mini-tts-3-0", "model_unusable"), ("  ", "model_unknown")],
)
async def test_unusable_model_is_refused_without_a_test_request(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
    model: str,
    error: str,
) -> None:
    """The account's list already says that this is not a chat model."""
    _mock_account_models(aioclient_mock)
    aioclient_mock.mock_calls.clear()
    result = await _choose_model(hass, setup_integration, model)
    assert result["errors"] == {"model": error}
    assert _urls(aioclient_mock) == [f"{BASE}/models"]


async def test_listed_model_by_another_alias_needs_no_test_request(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    """Mistral Medium is deprecated, so not in the dropdown, but still works."""
    entry = setup_integration
    _mock_account_models(aioclient_mock)
    aioclient_mock.mock_calls.clear()
    result = await _choose_model(hass, entry, "mistral-medium-latest")
    assert result["step_id"] == "settings"
    assert _urls(aioclient_mock) == [f"{BASE}/models"]
    await hass.config_entries.options.async_configure(result["flow_id"], {})
    await hass.async_block_till_done()
    assert "unlisted_model" not in entry.options


async def test_free_input_of_an_unloaded_entry_cannot_be_checked(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    result = await _choose_model(hass, mock_config_entry, FINE_TUNE)
    assert result["errors"] == {"model": "model_check_failed"}
    assert aioclient_mock.call_count == 0
