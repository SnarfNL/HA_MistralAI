"""The Mistral AI Conversation integration."""
from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from homeassistant.config_entries import ConfigEntry
from homeassistant.const import CONF_API_KEY
from homeassistant.core import HomeAssistant, callback
from homeassistant.exceptions import ConfigEntryAuthFailed, ConfigEntryNotReady
from homeassistant.helpers import config_validation as cv
from homeassistant.helpers import issue_registry as ir
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.event import async_track_time_interval

from ._models import (
    MODEL_CHECK_INTERVAL,
    async_check_model,
    async_clear_stale_issue,
)
from ._web_search import WebSearchConversations
from .api import MistralClient, api_access_issue_id
from .const import (
    CONF_API_REGION,
    CONF_MODEL,
    CONF_WEB_SEARCH,
    DEFAULT_API_REGION,
    DEFAULT_MODEL,
    DEFAULT_WEB_SEARCH,
    DOMAIN,
    REGION_GLOBAL,
    supports_web_search,
)

_LOGGER = logging.getLogger(__name__)

CONFIG_SCHEMA = cv.config_entry_only_config_schema(DOMAIN)

PLATFORMS = ["ai_task", "button", "conversation", "stt", "tts"]


@dataclass
class MistralRuntimeData:
    """Shared runtime data for a config entry."""

    client: MistralClient
    # The last errors from calls to Mistral, for the diagnostics file.
    errors: deque[dict[str, Any]]
    # HA conversation -> Mistral conversation, for follow-ups on the direct
    # web-search route. Bounded and expiring.
    web_search_convs: WebSearchConversations = field(
        default_factory=WebSearchConversations
    )
    # The TTS entity, registered while it is loaded so the refresh-voices
    # button can reach it.
    tts_entity: Any | None = field(default=None)
    # Last successful GET /v1/models result; None until fetched.
    models: list[dict[str, Any]] | None = field(default=None)


type MistralConfigEntry = ConfigEntry[MistralRuntimeData]


async def async_setup_entry(hass: HomeAssistant, entry: MistralConfigEntry) -> bool:
    """Set up Mistral AI Conversation from a config entry."""
    api_key = entry.data[CONF_API_KEY]
    # Entries from before regional inference have no region: global.
    region = entry.data.get(CONF_API_REGION, DEFAULT_API_REGION)
    session = async_get_clientsession(hass)

    # No test request for the key here: it would cost a little on every HA start. The
    # config flow runs it; a missing API access shows up in the log, in the
    # spoken error and in the repair issue.
    error, detail = await MistralClient.validate_key(
        session, api_key, region, probe_chat=False
    )
    if error == "invalid_auth":
        raise ConfigEntryAuthFailed("Invalid Mistral AI API key")
    if error:
        raise ConfigEntryNotReady(f"Cannot connect to Mistral AI: {detail}")

    _async_fix_web_search(hass, entry)
    async_clear_stale_issue(hass, entry)

    errors: deque[dict[str, Any]] = deque(maxlen=10)
    entry.runtime_data = MistralRuntimeData(
        client=MistralClient(hass, entry, session, api_key, errors, region),
        errors=errors,
    )

    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
    entry.async_on_unload(entry.add_update_listener(async_reload_entry))

    # Retired-model check (MA-14): in the background so startup is not
    # delayed, then once a day.
    entry.async_create_background_task(
        hass, async_check_model(hass, entry), "mistral_check_model"
    )

    # A task of the entry, so a reload or removal cancels a check that is still
    # waiting for Mistral; it would report on a model that is no longer used.
    @callback
    def _periodic_model_check(_now: datetime) -> None:
        entry.async_create_background_task(
            hass, async_check_model(hass, entry), "mistral_check_model"
        )

    entry.async_on_unload(
        async_track_time_interval(hass, _periodic_model_check, MODEL_CHECK_INTERVAL)
    )
    return True


def _async_fix_web_search(hass: HomeAssistant, entry: MistralConfigEntry) -> None:
    """Turn web search off when the saved model or region cannot use it (MA-30).

    Runs before the update listener is registered, so this write does not
    trigger a reload.
    """
    model = entry.options.get(CONF_MODEL, DEFAULT_MODEL)
    region = entry.data.get(CONF_API_REGION, DEFAULT_API_REGION)
    web_search = entry.options.get(CONF_WEB_SEARCH, DEFAULT_WEB_SEARCH)
    if web_search and not supports_web_search(model, region):
        if region != REGION_GLOBAL:
            _LOGGER.warning(
                "Web search turned off: it is not available on the %s regional endpoint",
                region,
            )
        else:
            _LOGGER.warning(
                "Web search turned off: model %s does not support it", model
            )
        hass.config_entries.async_update_entry(
            entry, options={**entry.options, CONF_WEB_SEARCH: False}
        )


async def async_unload_entry(hass: HomeAssistant, entry: MistralConfigEntry) -> bool:
    """Unload a config entry.

    HA drops ``entry.runtime_data`` only after the platforms have unloaded, so
    entities can finish their teardown (closing streams, cancelling pipelined
    TTS tasks) with the client still available.
    """
    unloaded = await hass.config_entries.async_unload_platforms(entry, PLATFORMS)
    if unloaded:
        # The client (and its count of refused requests) goes away with the
        # entry, so the repair issue would never be cleared otherwise.
        ir.async_delete_issue(hass, DOMAIN, api_access_issue_id(entry.entry_id))
    return unloaded


async def async_remove_entry(hass: HomeAssistant, entry: MistralConfigEntry) -> None:
    """Clear the "Mistral keeps refusing requests" issue of a removed entry.

    Also covers an entry that was never loaded, where unload does not run.
    """
    ir.async_delete_issue(hass, DOMAIN, api_access_issue_id(entry.entry_id))


async def async_reload_entry(hass: HomeAssistant, entry: MistralConfigEntry) -> None:
    """Reload entry when options change."""
    await hass.config_entries.async_reload(entry.entry_id)
