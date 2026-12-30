"""Config flow for Mistral AI Conversation."""
from __future__ import annotations

import logging
from typing import Any

try:
    # HA 2026.9+ validates with probatio; ``voluptuous`` is only an alias.
    import probatio as vol
except ImportError:  # pragma: no cover - HA < 2026.9 ships voluptuous only
    import voluptuous as vol  # type: ignore[no-redef]
from homeassistant import config_entries
from homeassistant.const import CONF_API_KEY, CONF_LLM_HASS_API
from homeassistant.core import callback
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import llm, selector
from homeassistant.helpers.aiohttp_client import async_get_clientsession

from ._models import (
    chat_model_choices,
    reasoning_choices,
    stt_model_choices,
    tts_model_choices,
)
from .api import MistralClient, describe_error
from .const import (
    API_REGIONS,
    CONF_API_REGION,
    CONF_MAX_TOKENS,
    CONF_MODEL,
    CONF_PROMPT,
    CONF_REASONING_EFFORT,
    CONF_STT_MODEL,
    CONF_TEMPERATURE,
    CONF_TTS_GAIN_DB,
    CONF_TTS_MODE,
    CONF_TTS_MODEL,
    CONF_WEB_SEARCH,
    CONF_WEB_SEARCH_MODE,
    CONF_WEB_SEARCH_TRIGGER,
    DEFAULT_API_REGION,
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL,
    DEFAULT_PROMPT,
    DEFAULT_STT_MODEL,
    DEFAULT_TEMPERATURE,
    DEFAULT_TTS_GAIN_DB,
    DEFAULT_TTS_MODE,
    DEFAULT_TTS_MODEL,
    DEFAULT_WEB_SEARCH,
    DEFAULT_WEB_SEARCH_MODE,
    DEFAULT_WEB_SEARCH_TRIGGER,
    DOMAIN,
    REASONING_EFFORT_DEFAULT,
    TTS_GAIN_DB_MAX,
    TTS_MODES,
    WEB_SEARCH_MODES,
    supports_web_search,
)

_LOGGER = logging.getLogger(__name__)

API_KEY_SCHEMA = vol.Schema(
    {
        vol.Required(CONF_API_KEY): selector.TextSelector(
            selector.TextSelectorConfig(type=selector.TextSelectorType.PASSWORD)
        ),
    }
)


def _key_and_region_schema(region: str) -> vol.Schema:
    """API key plus the inference region (first step and Reconfigure).

    The region is a suggested value, not a default: a submit without it
    (an older client, a test) stores nothing and means global.
    """
    return vol.Schema(
        {
            vol.Required(CONF_API_KEY): selector.TextSelector(
                selector.TextSelectorConfig(type=selector.TextSelectorType.PASSWORD)
            ),
            vol.Optional(
                CONF_API_REGION, description={"suggested_value": region}
            ): selector.SelectSelector(
                selector.SelectSelectorConfig(
                    options=API_REGIONS,
                    mode=selector.SelectSelectorMode.DROPDOWN,
                    translation_key="api_region",
                )
            ),
        }
    )


class MistralConversationConfigFlow(config_entries.ConfigFlow, domain=DOMAIN):
    """Handle the initial setup config flow."""

    VERSION = 1

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> config_entries.ConfigFlowResult:
        errors: dict[str, str] = {}

        region = DEFAULT_API_REGION
        if user_input is not None:
            region = user_input.get(CONF_API_REGION, DEFAULT_API_REGION)
            error = await self._test_api_key(user_input[CONF_API_KEY], region)
            if error:
                errors["base"] = error
            else:
                await self.async_set_unique_id(DOMAIN)
                self._abort_if_unique_id_configured()
                data = {CONF_API_KEY: user_input[CONF_API_KEY]}
                if CONF_API_REGION in user_input:
                    data[CONF_API_REGION] = region
                return self.async_create_entry(
                    title="Mistral AI Conversation", data=data
                )

        return self.async_show_form(
            step_id="user",
            data_schema=_key_and_region_schema(region),
            errors=errors,
            description_placeholders={
                "api_key_url": "https://console.mistral.ai/api-keys"
            },
        )

    async def async_step_reauth(
        self, entry_data: dict[str, Any]
    ) -> config_entries.ConfigFlowResult:
        """Handle reauth when API key becomes invalid."""
        return await self.async_step_reauth_confirm()

    async def async_step_reauth_confirm(
        self, user_input: dict[str, Any] | None = None
    ) -> config_entries.ConfigFlowResult:
        """Dialog to re-enter the API key."""
        errors: dict[str, str] = {}

        if user_input is not None:
            # The key is checked on the host of the entry's own region.
            error = await self._test_api_key(
                user_input[CONF_API_KEY],
                self._get_reauth_entry().data.get(CONF_API_REGION),
            )
            if error:
                errors["base"] = error
            else:
                return self.async_update_reload_and_abort(
                    self._get_reauth_entry(),
                    data_updates={CONF_API_KEY: user_input[CONF_API_KEY]},
                )

        return self.async_show_form(
            step_id="reauth_confirm",
            data_schema=API_KEY_SCHEMA,
            errors=errors,
        )

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> config_entries.ConfigFlowResult:
        """Change the API key or the region without removing the integration."""
        errors: dict[str, str] = {}
        entry = self._get_reconfigure_entry()
        region = entry.data.get(CONF_API_REGION, DEFAULT_API_REGION)

        if user_input is not None:
            region = user_input.get(CONF_API_REGION, region)
            error = await self._test_api_key(user_input[CONF_API_KEY], region)
            if error:
                errors["base"] = error
            else:
                data_updates = {CONF_API_KEY: user_input[CONF_API_KEY]}
                if CONF_API_REGION in user_input:
                    data_updates[CONF_API_REGION] = region
                if entry.state is not config_entries.ConfigEntryState.LOADED:
                    return self.async_update_reload_and_abort(
                        entry, data_updates=data_updates
                    )
                # A loaded entry reloads through its update listener; letting
                # async_update_reload_and_abort reload as well would repeat the
                # key check, which a free-tier key can fail with a rate limit.
                self.hass.config_entries.async_update_entry(
                    entry, data={**entry.data, **data_updates}
                )
                return self.async_abort(reason="reconfigure_successful")

        return self.async_show_form(
            step_id="reconfigure",
            data_schema=_key_and_region_schema(region),
            errors=errors,
        )

    async def _test_api_key(
        self, api_key: str, region: str | None = None
    ) -> str | None:
        try:
            error, _detail = await MistralClient.validate_key(
                async_get_clientsession(self.hass), api_key, region
            )
        except Exception:  # pylint: disable=broad-except
            _LOGGER.exception("Unexpected error testing API key")
            return "unknown"
        return error

    @staticmethod
    @callback
    def async_get_options_flow(
        config_entry: config_entries.ConfigEntry,
    ) -> MistralOptionsFlow:
        return MistralOptionsFlow()


class MistralOptionsFlow(config_entries.OptionsFlow):
    """Options in two steps: the models first, then the settings (MA-30).

    Home Assistant cannot show or hide a field while the form is open, so the
    web search and reasoning fields are only offered in step 2, and only for a
    model that supports them. HA injects self.config_entry as a read-only
    property.
    """

    def __init__(self) -> None:
        self._model: str = DEFAULT_MODEL
        self._stt_model: str = DEFAULT_STT_MODEL
        self._tts_model: str = DEFAULT_TTS_MODEL
        self._models: list[dict[str, Any]] | None = None

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> config_entries.ConfigFlowResult:
        """Step 1: the chat, speech-to-text and text-to-speech models.

        The dropdowns list the models of the user's account (and region);
        the built-in lists are the fallback.
        """
        if user_input is not None:
            self._model = user_input[CONF_MODEL]
            self._stt_model = user_input[CONF_STT_MODEL]
            self._tts_model = user_input[CONF_TTS_MODEL]
            return await self.async_step_settings()

        opts = self.config_entry.options
        model = opts.get(CONF_MODEL, DEFAULT_MODEL)
        stt_model = opts.get(CONF_STT_MODEL, DEFAULT_STT_MODEL)
        tts_model = opts.get(CONF_TTS_MODEL, DEFAULT_TTS_MODEL)
        models = self._models = await self._async_account_models()

        def dropdown(
            options: list[str], translation_key: str
        ) -> selector.SelectSelector:
            return selector.SelectSelector(
                selector.SelectSelectorConfig(
                    options=options,
                    mode=selector.SelectSelectorMode.DROPDOWN,
                    translation_key=translation_key,
                )
            )

        return self.async_show_form(
            step_id="init",
            data_schema=vol.Schema(
                {
                    vol.Optional(CONF_MODEL, default=model): dropdown(
                        chat_model_choices(models, model), "model"
                    ),
                    vol.Optional(CONF_STT_MODEL, default=stt_model): dropdown(
                        stt_model_choices(models, stt_model), "stt_model"
                    ),
                    vol.Optional(CONF_TTS_MODEL, default=tts_model): dropdown(
                        tts_model_choices(models, tts_model), "tts_model"
                    ),
                }
            ),
        )

    async def _async_account_models(self) -> list[dict[str, Any]] | None:
        """The account's models, fetched now; the last good list if that fails.

        None when the integration is not loaded (there is no client then) or
        no list was ever fetched: the dropdowns show the built-in lists.
        """
        runtime = getattr(self.config_entry, "runtime_data", None)
        if runtime is None:
            return None
        try:
            models = await runtime.client.list_models()
        except HomeAssistantError as err:
            _LOGGER.debug("Mistral model list unavailable: %s", describe_error(err))
            return runtime.models
        if not models:
            return runtime.models
        runtime.models = models
        return models

    async def async_step_settings(
        self, user_input: dict[str, Any] | None = None
    ) -> config_entries.ConfigFlowResult:
        """Step 2: the rest; web search and reasoning only for a supporting model."""
        opts = self.config_entry.options
        region = self.config_entry.data.get(CONF_API_REGION)
        capable = supports_web_search(self._model, region)

        if user_input is not None:
            # Clean up empty LLM API selection
            if not user_input.get(CONF_LLM_HASS_API):
                user_input.pop(CONF_LLM_HASS_API, None)
            data = {
                **user_input,
                CONF_MODEL: self._model,
                CONF_STT_MODEL: self._stt_model,
                CONF_TTS_MODEL: self._tts_model,
            }
            if not capable:
                # Saved as off. Mode and trigger phrases keep their values, so
                # they come back when a supporting model is chosen again.
                data[CONF_WEB_SEARCH] = False
                data[CONF_WEB_SEARCH_MODE] = opts.get(
                    CONF_WEB_SEARCH_MODE, DEFAULT_WEB_SEARCH_MODE
                )
                data[CONF_WEB_SEARCH_TRIGGER] = opts.get(
                    CONF_WEB_SEARCH_TRIGGER, DEFAULT_WEB_SEARCH_TRIGGER
                )
            return self.async_create_entry(title="", data=data)

        # Build LLM API options list
        hass_apis = [
            selector.SelectOptionDict(label=api.name, value=api.id)
            for api in llm.async_get_apis(self.hass)
        ]

        schema: dict[Any, Any] = {
            # ── System prompt ─────────────────────────────────────
            vol.Optional(
                CONF_PROMPT,
                default=opts.get(CONF_PROMPT, DEFAULT_PROMPT),
            ): selector.TemplateSelector(),
            # ── LLM API (Home Assistant device control) ───────────
            vol.Optional(
                CONF_LLM_HASS_API,
                description={
                    "suggested_value": opts.get(CONF_LLM_HASS_API),
                },
            ): selector.SelectSelector(
                selector.SelectSelectorConfig(
                    options=hass_apis,
                    multiple=True,
                )
            ),
            # ── Temperature ───────────────────────────────────────
            vol.Optional(
                CONF_TEMPERATURE,
                default=opts.get(CONF_TEMPERATURE, DEFAULT_TEMPERATURE),
            ): selector.NumberSelector(
                selector.NumberSelectorConfig(
                    min=0.0,
                    max=1.0,
                    step=0.05,
                    mode=selector.NumberSelectorMode.SLIDER,
                )
            ),
            # ── Max tokens ────────────────────────────────────────
            vol.Optional(
                CONF_MAX_TOKENS,
                default=opts.get(CONF_MAX_TOKENS, DEFAULT_MAX_TOKENS),
            ): selector.NumberSelector(
                selector.NumberSelectorConfig(
                    min=64,
                    max=8192,
                    step=64,
                    mode=selector.NumberSelectorMode.BOX,
                )
            ),
        }

        choices = reasoning_choices(self._model, self._models, opts)
        if choices:
            # ── Reasoning effort ──────────────────────────────────
            # The values differ per model. A saved value the chosen model does
            # not accept falls back to Mistral's default; for a model without
            # this field, nothing is saved.
            saved = opts.get(CONF_REASONING_EFFORT)
            schema[
                vol.Optional(
                    CONF_REASONING_EFFORT,
                    default=saved if saved in choices else REASONING_EFFORT_DEFAULT,
                )
            ] = selector.SelectSelector(
                selector.SelectSelectorConfig(
                    options=choices,
                    mode=selector.SelectSelectorMode.DROPDOWN,
                    translation_key="reasoning_effort",
                )
            )

        if capable:
            # Switching from a model without web search to one with it turns
            # web search on; a manual "off" on a supporting model is kept.
            previous = opts.get(CONF_MODEL, DEFAULT_MODEL)
            web_default = (
                opts.get(CONF_WEB_SEARCH, DEFAULT_WEB_SEARCH)
                if supports_web_search(previous, region)
                else True
            )
            schema.update(
                {
                    # ── Web search (beta) ─────────────────────────────────
                    vol.Optional(
                        CONF_WEB_SEARCH, default=web_default
                    ): selector.BooleanSelector(),
                    # ── Web search routing ────────────────────────────────
                    # 'model': the model calls a web_search tool when it needs
                    # one, keeping HA tools available on the same turn.
                    # 'always': legacy — every turn goes to the Conversations API,
                    # which is slower and carries no HA tools.
                    vol.Optional(
                        CONF_WEB_SEARCH_MODE,
                        default=opts.get(
                            CONF_WEB_SEARCH_MODE, DEFAULT_WEB_SEARCH_MODE
                        ),
                    ): selector.SelectSelector(
                        selector.SelectSelectorConfig(
                            options=WEB_SEARCH_MODES,
                            mode=selector.SelectSelectorMode.DROPDOWN,
                            translation_key="web_search_mode",
                        )
                    ),
                    # ── Web search trigger phrases (optional) ─────────────
                    # Comma-separated. When set, these take precedence over the
                    # routing mode: only utterances starting with one of them
                    # search (phrase stripped), everything else never does.
                    # Empty = let the mode above decide.
                    vol.Optional(
                        CONF_WEB_SEARCH_TRIGGER,
                        default=opts.get(
                            CONF_WEB_SEARCH_TRIGGER, DEFAULT_WEB_SEARCH_TRIGGER
                        ),
                    ): selector.TextSelector(),
                }
            )

        # ── TTS mode (stream vs batch) ────────────────────────
        # 'stream' uses Mistral's SSE WAV endpoint with sentence
        # pipelining for low time-to-first-audio. 'batch' issues a
        # single mp3 request. Direct tts.speak service calls
        # always use batch regardless of this setting.
        schema[
            vol.Optional(
                CONF_TTS_MODE,
                default=opts.get(CONF_TTS_MODE, DEFAULT_TTS_MODE),
            )
        ] = selector.SelectSelector(
            selector.SelectSelectorConfig(
                options=TTS_MODES,
                mode=selector.SelectSelectorMode.DROPDOWN,
                translation_key="tts_mode",
            )
        )

        # ── TTS volume boost ──────────────────────────────────
        # Mistral has no volume parameter, so the audio is scaled here.
        # 0 = unchanged (the default).
        schema[
            vol.Optional(
                CONF_TTS_GAIN_DB,
                default=opts.get(CONF_TTS_GAIN_DB, DEFAULT_TTS_GAIN_DB),
            )
        ] = selector.NumberSelector(
            selector.NumberSelectorConfig(
                min=0,
                max=TTS_GAIN_DB_MAX,
                step=1,
                unit_of_measurement="dB",
                mode=selector.NumberSelectorMode.SLIDER,
            )
        )

        return self.async_show_form(step_id="settings", data_schema=vol.Schema(schema))
