"""Names from the home, sent along with speech recognition (MA-18)."""
from __future__ import annotations

import pytest
from homeassistant.components import stt
from homeassistant.components.homeassistant.exposed_entities import async_expose_entity
from homeassistant.core import HomeAssistant
from homeassistant.helpers import area_registry as ar
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers import floor_registry as fr
from pytest_homeassistant_custom_component.common import MockConfigEntry
from pytest_homeassistant_custom_component.test_util.aiohttp import (
    AiohttpClientMocker,
)

from custom_components.mistral_conversation._home_names import pick_names

from .conftest import BASE, load_fixture
from .test_platforms import _transcribe


def test_pick_names_keeps_group_order_and_sorts_within_a_group() -> None:
    assert pick_names([["b", "A"], ["d", "c"]], 10) == ["A", "b", "c", "d"]
    assert pick_names([["A", "b"], ["c", "d"]], 10) == ["A", "b", "c", "d"]


def test_pick_names_drops_duplicates_and_empty_names() -> None:
    groups = [["Hue  Go", ""], ["hue go", " ", "Serre "]]
    assert pick_names(groups, 10) == ["Hue Go", "Serre"]


def test_pick_names_stops_at_the_limit() -> None:
    names = [f"lamp {i:03}" for i in range(150)]
    assert pick_names([["serre"], names], 100) == ["serre", *names[:99]]


@pytest.fixture
async def home(hass: HomeAssistant, setup_integration: MockConfigEntry) -> str:
    """One exposed lamp with an alias, one hidden lamp, an area and a floor."""
    entities = er.async_get(hass)
    lamp = entities.async_get_or_create(
        "light", "demo", "go", suggested_object_id="hue_go", original_name="Hue Go"
    )
    entities.async_update_entity(lamp.entity_id, aliases={"sfeerlamp"})
    hidden = entities.async_get_or_create(
        "light", "demo", "secret", suggested_object_id="secret"
    )
    hass.states.async_set(lamp.entity_id, "off", {"friendly_name": "Hue Go"})
    hass.states.async_set(hidden.entity_id, "off", {"friendly_name": "Geheim"})
    # A default-exposed entity of this integration or HA itself must not matter.
    for state in hass.states.async_all():
        async_expose_entity(
            hass, "conversation", state.entity_id, state.entity_id == lamp.entity_id
        )
    floor = fr.async_get(hass).async_create("Begane grond", aliases={"beneden"})
    ar.async_get(hass).async_create(
        "Serre", aliases={"wintertuin"}, floor_id=floor.floor_id
    )
    return lamp.entity_id


async def _turn_on(hass: HomeAssistant, entry: MockConfigEntry) -> None:
    hass.config_entries.async_update_entry(entry, options={"stt_home_names": True})
    await hass.async_block_till_done()


async def _sent_names(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> list[str]:
    result = await _transcribe(hass)
    assert result.result is stt.SpeechResultState.SUCCESS
    form = aioclient_mock.mock_calls[-1][2]
    return [
        value for options, _, value in form._fields if options["name"] == "context_bias"
    ]


@pytest.fixture(autouse=True)
def transcription(
    setup_integration: MockConfigEntry, aioclient_mock: AiohttpClientMocker
) -> None:
    aioclient_mock.post(
        f"{BASE}/audio/transcriptions", text=load_fixture("transcription.json")
    )


async def test_no_names_are_sent_by_default(
    hass: HomeAssistant, home: str, aioclient_mock: AiohttpClientMocker
) -> None:
    assert await _sent_names(hass, aioclient_mock) == []


async def test_names_are_sent_aliases_and_areas_first(
    hass: HomeAssistant,
    home: str,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    await _turn_on(hass, setup_integration)
    assert await _sent_names(hass, aioclient_mock) == [
        "sfeerlamp",
        "Serre",
        "wintertuin",
        "Begane grond",
        "beneden",
        "Hue Go",
    ]


async def test_changes_in_the_home_are_picked_up(
    hass: HomeAssistant,
    home: str,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    await _turn_on(hass, setup_integration)
    before = await _sent_names(hass, aioclient_mock)

    ar.async_get(hass).async_create("Zolder")
    await hass.async_block_till_done()
    assert set(await _sent_names(hass, aioclient_mock)) == {*before, "Zolder"}

    fr.async_get(hass).async_create("Kelder")
    await hass.async_block_till_done()
    assert "Kelder" in await _sent_names(hass, aioclient_mock)

    er.async_get(hass).async_update_entity(home, aliases={"leeslamp"})
    await hass.async_block_till_done()
    names = await _sent_names(hass, aioclient_mock)
    assert "leeslamp" in names
    assert "sfeerlamp" not in names

    async_expose_entity(hass, "conversation", home, False)
    await hass.async_block_till_done()
    names = await _sent_names(hass, aioclient_mock)
    assert "Hue Go" not in names
    assert "leeslamp" not in names

    async_expose_entity(hass, "conversation", "light.later", True)
    await _sent_names(hass, aioclient_mock)
    hass.states.async_set("light.later", "off", {"friendly_name": "Later"})
    await hass.async_block_till_done()
    assert "Later" in await _sent_names(hass, aioclient_mock)


async def test_names_are_collected_once(
    hass: HomeAssistant,
    home: str,
    setup_integration: MockConfigEntry,
    aioclient_mock: AiohttpClientMocker,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from custom_components.mistral_conversation._home_names import HomeNames

    await _turn_on(hass, setup_integration)
    calls = []
    collect = HomeNames._async_collect
    monkeypatch.setattr(
        HomeNames, "_async_collect", lambda self: calls.append(1) or collect(self)
    )
    first = await _sent_names(hass, aioclient_mock)
    assert await _sent_names(hass, aioclient_mock) == first
    assert len(calls) == 1
