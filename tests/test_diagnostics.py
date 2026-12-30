"""Diagnostics download (MA-14): settings, versions, last errors — never the key."""
from __future__ import annotations

import pytest
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from pytest_homeassistant_custom_component.common import MockConfigEntry
from pytest_homeassistant_custom_component.test_util.aiohttp import (
    AiohttpClientMocker,
)

from custom_components.mistral_conversation.api import mistral_error
from custom_components.mistral_conversation.diagnostics import (
    async_get_config_entry_diagnostics,
)

from .conftest import API_KEY, BASE


async def test_diagnostics_content(
    hass: HomeAssistant, setup_integration: MockConfigEntry
) -> None:
    entry = setup_integration
    entry.runtime_data.client.record(
        "tts", mistral_error("api_error", status="404"), 404
    )
    diag = await async_get_config_entry_diagnostics(hass, entry)
    assert diag["entry"]["data"]["api_key"] == "**REDACTED**"
    assert diag["entry"]["options"] == dict(entry.options)
    assert diag["versions"]["home_assistant"]
    assert diag["versions"]["integration"]
    assert diag["model"]["configured"] == "ministral-8b-latest"
    assert diag["recent_errors"][-1]["source"] == "tts"
    assert diag["recent_errors"][-1]["status"] == 404
    assert diag["recent_errors"][-1]["error"] == "api_error"
    assert diag["voices_loaded"] == 2


@pytest.mark.parametrize(
    ("options", "available"),
    [
        ({"model": "ministral-8b-latest"}, True),
        ({"model": "open-mistral-nemo"}, False),
        # Typed in by the user (MA-32): not in the list, which says nothing.
        ({"model": "ft:my-model", "unlisted_model": "ft:my-model"}, None),
    ],
)
async def test_diagnostics_model_available(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
    options: dict[str, str],
    available: bool | None,
) -> None:
    entry = setup_integration
    aioclient_mock.post(f"{BASE}/chat/completions", json={})
    hass.config_entries.async_update_entry(entry, options=options)
    await hass.async_block_till_done(wait_background_tasks=True)
    diag = await async_get_config_entry_diagnostics(hass, entry)
    assert diag["model"] == {"configured": options["model"], "available": available}


async def test_diagnostics_never_contains_api_key(
    hass: HomeAssistant, setup_integration: MockConfigEntry
) -> None:
    entry = setup_integration
    entry.runtime_data.client.record("setup", HomeAssistantError(f"bad {API_KEY}"))
    entry.runtime_data.errors.append(
        {"time": "t", "source": "x", "status": None, "error": f"leak {API_KEY}"}
    )
    diag = await async_get_config_entry_diagnostics(hass, entry)
    assert API_KEY not in str(diag)


async def test_diagnostics_keeps_last_ten_errors(
    hass: HomeAssistant, setup_integration: MockConfigEntry
) -> None:
    entry = setup_integration
    for _ in range(12):
        entry.runtime_data.client.record(
            "conversation", mistral_error("rate_limited"), 429
        )
    diag = await async_get_config_entry_diagnostics(hass, entry)
    assert len(diag["recent_errors"]) == 10


async def test_diagnostics_record_of_a_429_holds_the_code_only(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    entry = setup_integration
    aioclient_mock.clear_requests()
    aioclient_mock.get(
        f"{BASE}/models",
        status=429,
        headers={"Retry-After": "30"},
        json={"message": "Rate limit exceeded", "type": "rate_limited", "code": "1300"},
    )
    with pytest.raises(HomeAssistantError):
        async with entry.runtime_data.client.request(
            "get", "/models", timeout=5, source="setup"
        ):
            pass
    diag = await async_get_config_entry_diagnostics(hass, entry)
    record = diag["recent_errors"][-1]
    assert record["code"] == "1300"
    assert record["status"] == 429
    assert record["error"] == "rate_limited"
    assert set(record) == {"time", "source", "status", "error", "code"}
    text = str(diag)
    assert "Rate limit exceeded" not in text
    assert "api.mistral.ai/v1/models" not in text
    assert "Retry-After" not in text
    assert API_KEY not in text
