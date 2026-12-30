"""Names from the user's home, to help Voxtral recognise them (MA-18).

Mistral's transcription endpoint takes ``context_bias``: words and phrases that
are likely to be spoken. This collects the names that Assist can use.
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from homeassistant.components.conversation import DOMAIN as CONVERSATION_DOMAIN
from homeassistant.components.homeassistant.exposed_entities import (
    async_listen_entity_updates,
    async_should_expose,
)
from homeassistant.const import MATCH_ALL
from homeassistant.core import CALLBACK_TYPE, Event, HomeAssistant, callback
from homeassistant.helpers import area_registry as ar
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers import floor_registry as fr
from homeassistant.helpers.event import async_track_state_added_domain

from .const import STT_MAX_HOME_NAMES


def pick_names(groups: Iterable[Iterable[str]], limit: int) -> list[str]:
    """The first *limit* names: group by group, each group sorted.

    The same names always give the same list. Names that differ only in case
    or spacing are listed once.
    """
    picked: dict[str, str] = {}
    for group in groups:
        names = (" ".join(name.split()) for name in group)
        for name in sorted(names, key=lambda n: (n.casefold(), n)):
            if name:
                picked.setdefault(name.casefold(), name)
    return list(picked.values())[:limit]


class HomeNames:
    """The names in the user's home, cached until something changes."""

    def __init__(self, hass: HomeAssistant) -> None:
        self._hass = hass
        self._names: list[str] | None = None

    @callback
    def async_listen(self) -> list[CALLBACK_TYPE]:
        """Forget the names when they may have changed; returns the unsubscribers."""
        bus = self._hass.bus
        return [
            bus.async_listen(er.EVENT_ENTITY_REGISTRY_UPDATED, self._async_forget),
            bus.async_listen(dr.EVENT_DEVICE_REGISTRY_UPDATED, self._async_forget),
            bus.async_listen(ar.EVENT_AREA_REGISTRY_UPDATED, self._async_forget),
            bus.async_listen(fr.EVENT_FLOOR_REGISTRY_UPDATED, self._async_forget),
            # Entities that show up later (at startup, or without a registry entry).
            async_track_state_added_domain(self._hass, MATCH_ALL, self._async_forget),
            async_listen_entity_updates(
                self._hass, CONVERSATION_DOMAIN, self._async_forget
            ),
        ]

    @callback
    def _async_forget(self, _event: Event[Any] | None = None) -> None:
        self._names = None

    @callback
    def async_get(self) -> list[str]:
        """At most STT_MAX_HOME_NAMES names, the ones people chose first.

        Aliases, areas and floors come before entity names: they are short and
        what people really say, and there are far fewer of them.
        """
        if self._names is None:
            self._names = self._async_collect()
        return self._names

    @callback
    def _async_collect(self) -> list[str]:
        registry = er.async_get(self._hass)
        aliases: list[str] = []
        entities: list[str] = []
        for state in self._hass.states.async_all():
            if not async_should_expose(
                self._hass, CONVERSATION_DOMAIN, state.entity_id
            ):
                continue
            entities.append(state.name)
            if entry := registry.async_get(state.entity_id):
                # Newer HA versions also keep a marker for the entity's own name.
                aliases += [a for a in entry.aliases if isinstance(a, str)]
        areas: list[str] = []
        for area in ar.async_get(self._hass).async_list_areas():
            areas += [area.name, *area.aliases]
        floors: list[str] = []
        for floor in fr.async_get(self._hass).async_list_floors():
            floors += [floor.name, *floor.aliases]
        return pick_names([aliases, areas, floors, entities], STT_MAX_HOME_NAMES)
