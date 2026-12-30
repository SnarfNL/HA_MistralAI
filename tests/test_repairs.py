"""Retired-model repair (MA-14): detection, suggested replacement, fix flow."""
from __future__ import annotations

import asyncio
import json

import pytest
from homeassistant.core import HomeAssistant
from homeassistant.helpers import issue_registry as ir
from homeassistant.setup import async_setup_component
from homeassistant.util import dt as dt_util
from pytest_homeassistant_custom_component.common import (
    MockConfigEntry,
    async_fire_time_changed,
)
from pytest_homeassistant_custom_component.test_util.aiohttp import (
    AiohttpClientMocker,
    AiohttpClientMockResponse,
)

from custom_components.mistral_conversation._models import (
    MODEL_CHECK_INTERVAL,
    async_check_model,
    issue_id,
    suggest_replacement,
)
from custom_components.mistral_conversation.const import DOMAIN

from .conftest import BASE, load_fixture

MODELS = json.loads(load_fixture("models.json"))["data"]


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        # rule 1: the -latest alias of the same model name
        ("ministral-8b-2410", "ministral-8b-latest"),
        # rule 2: first recommended model of the same family
        ("ministral-9b-latest", "ministral-8b-latest"),
        ("mistral-tiny-2312", "mistral-small-latest"),
        # rule 3: the default model
        ("open-mistral-nemo", "ministral-8b-latest"),
    ],
)
def test_suggest_replacement(model: str, expected: str) -> None:
    assert suggest_replacement(model, MODELS) == expected


def _issue(hass: HomeAssistant, entry: MockConfigEntry) -> ir.IssueEntry | None:
    return ir.async_get(hass).async_get_issue(DOMAIN, issue_id(entry.entry_id))


async def _set_model(hass: HomeAssistant, entry: MockConfigEntry, model: str) -> None:
    hass.config_entries.async_update_entry(entry, options={"model": model})
    await hass.async_block_till_done()


async def test_retired_model_creates_issue_and_available_model_clears_it(
    hass: HomeAssistant, setup_integration: MockConfigEntry
) -> None:
    entry = setup_integration
    await _set_model(hass, entry, "open-mistral-nemo")
    await async_check_model(hass, entry)
    issue = _issue(hass, entry)
    assert issue is not None
    assert issue.is_fixable
    assert issue.translation_placeholders == {
        "model": "open-mistral-nemo",
        "replacement": "ministral-8b-latest",
    }

    await _set_model(hass, entry, "ministral-14b-latest")
    await async_check_model(hass, entry)
    assert _issue(hass, entry) is None


async def test_check_runs_in_the_background_at_setup(
    hass: HomeAssistant,
    mock_config_entry: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    hass.config_entries.async_update_entry(
        mock_config_entry, options={"model": "open-mistral-nemo"}
    )
    assert await async_setup_component(hass, "homeassistant", {})
    aioclient_mock.get(f"{BASE}/models", text=load_fixture("models.json"))
    aioclient_mock.get(
        "https://api.mistral.ai/v2/audio/voices", text=load_fixture("voices.json")
    )
    assert await hass.config_entries.async_setup(mock_config_entry.entry_id)
    await hass.async_block_till_done()
    assert _issue(hass, mock_config_entry) is not None
    assert mock_config_entry.runtime_data.models == MODELS


async def test_model_check_failure_changes_nothing(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    entry = setup_integration
    # The reload after this options change already ran the check in the
    # background, so the issue exists; a useless model list must keep it as is.
    await _set_model(hass, entry, "open-mistral-nemo")
    before = _issue(hass, entry)
    assert before is not None
    aioclient_mock.clear_requests()
    aioclient_mock.get(f"{BASE}/models", status=429, headers={"Retry-After": "0"})
    await async_check_model(hass, entry)
    assert _issue(hass, entry) == before
    assert entry.runtime_data.models == MODELS


async def test_model_check_ignores_malformed_list(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    entry = setup_integration
    # The reload after this options change already ran the check in the
    # background, so the issue exists; a useless model list must keep it as is.
    await _set_model(hass, entry, "open-mistral-nemo")
    before = _issue(hass, entry)
    assert before is not None
    aioclient_mock.clear_requests()
    aioclient_mock.get(f"{BASE}/models", json={"object": "list"})
    await async_check_model(hass, entry)
    assert _issue(hass, entry) == before
    assert entry.runtime_data.models == MODELS


async def test_fix_flow_applies_replacement_and_clears_issue(
    hass: HomeAssistant, setup_integration: MockConfigEntry
) -> None:
    entry = setup_integration
    await _set_model(hass, entry, "open-mistral-nemo")
    await async_check_model(hass, entry)
    assert await async_setup_component(hass, "repairs", {})
    manager = hass.data["repairs"]["flow_manager"]

    result = await manager.async_init(
        DOMAIN, data={"issue_id": issue_id(entry.entry_id)}
    )
    assert result["step_id"] == "confirm"
    assert result["description_placeholders"] == {
        "model": "open-mistral-nemo",
        "replacement": "ministral-8b-latest",
    }
    result = await manager.async_configure(result["flow_id"], {})
    await hass.async_block_till_done()

    assert result["type"] == "create_entry"
    assert entry.options["model"] == "ministral-8b-latest"
    assert _issue(hass, entry) is None


async def test_fix_flow_for_a_removed_entry_just_closes(
    hass: HomeAssistant, setup_integration: MockConfigEntry
) -> None:
    from custom_components.mistral_conversation.repairs import async_create_fix_flow

    flow = await async_create_fix_flow(
        hass, "model_retired_gone", {"entry_id": "gone", "replacement": "x"}
    )
    flow.hass = hass
    result = await flow.async_step_confirm({})
    assert result["type"] == "create_entry"


def _models_then_rate_limited():
    """/models answers once (the key check), then only 429 (the model check)."""
    calls = {"n": 0}

    async def respond(method, url, data):
        from pytest_homeassistant_custom_component.test_util.aiohttp import (
            AiohttpClientMockResponse,
        )

        calls["n"] += 1
        if calls["n"] == 1:
            return AiohttpClientMockResponse(method, url, text=load_fixture("models.json"))
        return AiohttpClientMockResponse(
            method, url, status=429, headers={"Retry-After": "0"}
        )

    return respond


async def _stale_issue(hass, entry, aioclient_mock) -> None:
    """Issue raised for a retired model, then the user picks a valid model
    while the model check after the reload is rate-limited."""
    await _set_model(hass, entry, "open-mistral-nemo")
    assert _issue(hass, entry) is not None
    aioclient_mock.clear_requests()
    aioclient_mock.get(
        "https://api.mistral.ai/v2/audio/voices", text=load_fixture("voices.json")
    )
    aioclient_mock.get(f"{BASE}/models", side_effect=_models_then_rate_limited())
    await _set_model(hass, entry, "mistral-large-latest")


async def test_stale_issue_is_cleared_after_a_manual_model_change(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    entry = setup_integration
    await _stale_issue(hass, entry, aioclient_mock)
    assert entry.options["model"] == "mistral-large-latest"
    assert _issue(hass, entry) is None


async def test_stale_fix_flow_never_overwrites_a_manual_model_choice(
    hass: HomeAssistant, setup_integration: MockConfigEntry
) -> None:
    from custom_components.mistral_conversation.repairs import async_create_fix_flow

    entry = setup_integration
    await _set_model(hass, entry, "mistral-large-latest")
    flow = await async_create_fix_flow(
        hass,
        issue_id(entry.entry_id),
        {
            "entry_id": entry.entry_id,
            "model": "open-mistral-nemo",
            "replacement": "ministral-8b-latest",
        },
    )
    flow.hass = hass
    result = await flow.async_step_init()
    assert result["type"] == "create_entry"
    assert entry.options["model"] == "mistral-large-latest"


@pytest.mark.parametrize(
    ("status", "retired"), [(200, False), (500, False), (404, True)]
)
async def test_unlisted_model_is_retired_only_when_mistral_refuses_it(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
    status: int,
    retired: bool,
) -> None:
    """A typed-in model is never in the list, so that alone says nothing (MA-32)."""
    entry = setup_integration
    aioclient_mock.post(f"{BASE}/chat/completions", status=status, json={})
    hass.config_entries.async_update_entry(
        entry, options={"model": "ft:my-model", "unlisted_model": "ft:my-model"}
    )
    await hass.async_block_till_done()
    await async_check_model(hass, entry)
    assert (_issue(hass, entry) is not None) is retired


async def test_unlisted_model_that_works_again_clears_the_issue(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    entry = setup_integration
    # Without the mark (an older entry) a model outside the list is retired.
    await _set_model(hass, entry, "ft:my-model")
    await async_check_model(hass, entry)
    assert _issue(hass, entry) is not None
    aioclient_mock.post(f"{BASE}/chat/completions", json={})
    hass.config_entries.async_update_entry(
        entry, options={"model": "ft:my-model", "unlisted_model": "ft:my-model"}
    )
    await hass.async_block_till_done()
    await async_check_model(hass, entry)
    assert _issue(hass, entry) is None


@pytest.mark.parametrize("change", ["other_model", "remove", "none"])
async def test_daily_check_does_not_report_a_replaced_model(
    hass: HomeAssistant,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
    change: str,
) -> None:
    """The test request can still be open when the user picks another model."""
    entry = setup_integration
    url = f"{BASE}/chat/completions"
    aioclient_mock.post(url, json={})
    hass.config_entries.async_update_entry(
        entry, options={"model": "ft:my-model", "unlisted_model": "ft:my-model"}
    )
    await hass.async_block_till_done(wait_background_tasks=True)
    assert _issue(hass, entry) is None

    asked, answer = asyncio.Event(), asyncio.Event()

    async def _slow_404(method, url, data) -> AiohttpClientMockResponse:
        asked.set()
        await answer.wait()
        return AiohttpClientMockResponse(method, url, status=404, json={})

    aioclient_mock.clear_requests()
    aioclient_mock.get(f"{BASE}/models", text=load_fixture("models.json"))
    aioclient_mock.get(
        "https://api.mistral.ai/v2/audio/voices", text=load_fixture("voices.json")
    )
    aioclient_mock.post(url, side_effect=_slow_404)
    async_fire_time_changed(hass, dt_util.utcnow() + MODEL_CHECK_INTERVAL)
    async with asyncio.timeout(5):
        await asked.wait()

    if change == "other_model":
        await _set_model(hass, entry, "mistral-large-latest")
    elif change == "remove":
        await hass.config_entries.async_remove(entry.entry_id)
    answer.set()
    await hass.async_block_till_done(wait_background_tasks=True)
    assert (_issue(hass, entry) is not None) is (change == "none")
