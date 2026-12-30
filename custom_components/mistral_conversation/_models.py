"""Which Mistral models exist, and what to suggest when one is retired (MA-14).

Also builds the model dropdowns of the options from the account's model list.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Callable, Mapping
from datetime import timedelta
from typing import TYPE_CHECKING, Any

from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import issue_registry as ir

from .api import describe_error
from .const import (
    CHAT_MODELS,
    CONF_MODEL,
    CONF_REASONING_EFFORT,
    DEFAULT_MODEL,
    DOMAIN,
    REASONING_EFFORT_DEFAULT,
    REASONING_EFFORTS,
    STT_MODELS,
    TTS_MODELS,
)

if TYPE_CHECKING:
    from . import MistralConfigEntry

_LOGGER = logging.getLogger(__name__)

# Mistral retires models without warning, and HA can run for weeks.
MODEL_CHECK_INTERVAL = timedelta(hours=24)
# A dated or -latest suffix: ministral-8b-2410, mistral-small-latest.
_VERSION_SUFFIX = re.compile(r"-(\d{4}|latest)$")


def issue_id(entry_id: str) -> str:
    """Repair issue id for the retired-model issue of one config entry."""
    return f"model_retired_{entry_id}"


def model_available(model: str, models: list[dict[str, Any]]) -> bool:
    """True when *model* is an id or alias in a GET /v1/models list."""
    for item in models:
        aliases = item.get("aliases")
        if model == item.get("id") or (isinstance(aliases, list) and model in aliases):
            return True
    return False


def suggest_replacement(model: str, models: list[dict[str, Any]]) -> str:
    """The model to suggest instead of the retired *model*.

    1. The ``-latest`` alias of the same model name, if it exists.
    2. Else the first recommended model (``CHAT_MODELS``) of the same family,
       the text before the first ``-`` (``ministral``, ``mistral``).
    3. Else ``DEFAULT_MODEL``.
    """
    latest = f"{_VERSION_SUFFIX.sub('', model)}-latest"
    if latest != model and model_available(latest, models):
        return latest
    family = model.split("-")[0]
    for candidate in CHAT_MODELS:
        if candidate.split("-")[0] == family and model_available(candidate, models):
            return candidate
    return DEFAULT_MODEL


# ---------------------------------------------------------------------------
# Model dropdowns (options flow)
# ---------------------------------------------------------------------------


def _capabilities(card: dict[str, Any]) -> dict[str, Any]:
    caps = card.get("capabilities")
    return caps if isinstance(caps, dict) else {}


def _offline(details: Any, realtime_only: bool) -> bool:
    """True when the model takes a whole request (not only a realtime session).

    Mistral lists the modes (``offline``, ``realtime``) in the details of an
    audio model; without them, *realtime_only* decides.
    """
    modes = details.get("modes") if isinstance(details, dict) else None
    if isinstance(modes, list) and modes:
        return "offline" in modes
    return not realtime_only


def is_chat_model(card: dict[str, Any]) -> bool:
    """A chat model that can call tools (needed to control Home Assistant)."""
    caps = _capabilities(card)
    return bool(caps.get("completion_chat")) and bool(caps.get("function_calling"))


def is_stt_model(card: dict[str, Any]) -> bool:
    """A model for /v1/audio/transcriptions; realtime-only models are left out."""
    caps = _capabilities(card)
    return bool(caps.get("audio_transcription")) and _offline(
        card.get("audio_transcription_capabilities"),
        bool(caps.get("audio_transcription_realtime")),
    )


def is_tts_model(card: dict[str, Any]) -> bool:
    """A model for /v1/audio/speech that can return mp3 (batch) and wav (stream)."""
    if not _capabilities(card).get("audio_speech"):
        return False
    details = card.get("audio_speech_capabilities")
    if not _offline(details, False):
        return False
    formats = details.get("response_formats") if isinstance(details, dict) else None
    if isinstance(formats, list) and formats:
        return {"mp3", "wav"} <= set(formats)
    return True


def _names(card: dict[str, Any]) -> set[str]:
    """The id and the aliases of one GET /v1/models entry."""
    names = {card["id"]} if isinstance(card.get("id"), str) and card["id"] else set()
    aliases = card.get("aliases")
    if isinstance(aliases, list):
        names.update(a for a in aliases if isinstance(a, str) and a)
    return names


def _pick(names: set[str], preferred: list[str]) -> str:
    """The name to show for a model: ours, else ``-latest``, else the shortest."""
    for name in preferred:
        if name in names:
            return name
    return min(names, key=lambda n: (not n.endswith("-latest"), len(n), n))


def _account_models(
    models: list[dict[str, Any]],
    kind: Callable[[dict[str, Any]], bool],
    preferred: list[str],
) -> list[str]:
    """The models of one *kind* on the account, each model once.

    Mistral lists a model under several ids that are aliases of each other
    (``mistral-small-2603``, ``mistral-small-latest``); they are shown as one.
    Deprecated (Mistral has announced the end) and archived models are left
    out. Our own picks (*preferred*) come first, in their order, then the
    others by name.
    """
    groups: list[set[str]] = []
    for card in models:
        if not kind(card) or card.get("deprecation") or card.get("archived"):
            continue
        names = _names(card)
        if not names:
            continue
        for group in [g for g in groups if g & names]:
            names |= group
            groups.remove(group)
        groups.append(names)
    shown = {_pick(group, preferred) for group in groups}
    return [m for m in preferred if m in shown] + sorted(shown - set(preferred))


def _choices(
    models: list[dict[str, Any]] | None,
    kind: Callable[[dict[str, Any]], bool],
    preferred: list[str],
    current: str,
) -> list[str]:
    """The dropdown: the account's models, else *preferred*; *current* is always in.

    The built-in list is used when no list could be fetched, or when it
    holds no model of this kind (an odd answer must not empty the dropdown).
    """
    choices = _account_models(models or [], kind, preferred) or list(preferred)
    if current not in choices:
        choices.append(current)
    return choices


def chat_model_choices(models: list[dict[str, Any]] | None, current: str) -> list[str]:
    """Chat models for the *AI model* dropdown."""
    return _choices(models, is_chat_model, CHAT_MODELS, current)


def stt_model_choices(models: list[dict[str, Any]] | None, current: str) -> list[str]:
    """Transcription models for the *Speech-to-text model* dropdown."""
    return _choices(models, is_stt_model, STT_MODELS, current)


def tts_model_choices(models: list[dict[str, Any]] | None, current: str) -> list[str]:
    """Speech models for the *Text-to-speech model* dropdown."""
    return _choices(models, is_tts_model, TTS_MODELS, current)


# ---------------------------------------------------------------------------
# Reasoning effort
# ---------------------------------------------------------------------------


def _account_efforts(
    model: str, models: list[dict[str, Any]] | None
) -> list[str] | None:
    """What GET /v1/models says about *model*; None when it does not tell.

    An empty list means that the model takes no ``reasoning_effort``.
    """
    for card in models or []:
        efforts = card.get("reasoning_efforts")
        if model in _names(card) and isinstance(efforts, list):
            return [effort for effort in efforts if isinstance(effort, str) and effort]
    return None


def reasoning_efforts(model: str, models: list[dict[str, Any]] | None) -> list[str]:
    """The ``reasoning_effort`` values *model* accepts, as far as we know.

    The account's list decides; without an answer there, the built-in list.
    """
    efforts = _account_efforts(model, models)
    return list(REASONING_EFFORTS.get(model, [])) if efforts is None else efforts


def reasoning_choices(
    model: str, models: list[dict[str, Any]] | None, options: Mapping[str, Any]
) -> list[str]:
    """The *Reasoning effort* dropdown; empty when *model* takes no such setting.

    When the account's list does not tell (Mistral is unreachable, for example),
    the saved value of an unchanged model stays, so saving another setting does
    not lose it.
    """
    efforts = reasoning_efforts(model, models)
    saved = options.get(CONF_REASONING_EFFORT, REASONING_EFFORT_DEFAULT)
    if (
        saved not in (REASONING_EFFORT_DEFAULT, *efforts)
        and model == options.get(CONF_MODEL, DEFAULT_MODEL)
        and _account_efforts(model, models) is None
    ):
        efforts.append(saved)
    return [REASONING_EFFORT_DEFAULT, *efforts] if efforts else []


def reasoning_params(
    options: Mapping[str, Any], models: list[dict[str, Any]] | None
) -> dict[str, str]:
    """The reasoning part of a chat request; empty for Mistral's own default.

    A ``-latest`` name can move to a model with other values. A saved value that
    the account's list no longer has is left out, so requests keep working.
    """
    effort = options.get(CONF_REASONING_EFFORT, REASONING_EFFORT_DEFAULT)
    accepted = _account_efforts(options.get(CONF_MODEL, DEFAULT_MODEL), models)
    if effort == REASONING_EFFORT_DEFAULT or (
        accepted is not None and effort not in accepted
    ):
        return {}
    return {"reasoning_effort": effort}


def async_clear_stale_issue(hass: HomeAssistant, entry: MistralConfigEntry) -> None:
    """Delete the retired-model issue if it is about another model than now.

    The user may have picked a new model by hand while the next model check
    could not run (a rate-limited /models call leaves the issue as it was).
    """
    issue = ir.async_get(hass).async_get_issue(DOMAIN, issue_id(entry.entry_id))
    if issue is None:
        return
    model = entry.options.get(CONF_MODEL, DEFAULT_MODEL)
    if (issue.data or {}).get("model") != model:
        ir.async_delete_issue(hass, DOMAIN, issue_id(entry.entry_id))


async def async_check_model(hass: HomeAssistant, entry: MistralConfigEntry) -> None:
    """Raise or clear the ``model_retired`` repair issue. Never raises itself.

    A failed or empty model list says nothing about the configured model, so
    it changes nothing (free-tier keys are often rate-limited).
    """
    try:
        models = await entry.runtime_data.client.list_models()
    except HomeAssistantError as err:
        _LOGGER.debug("Mistral model list unavailable: %s", describe_error(err))
        return
    if not models:
        _LOGGER.debug("Mistral model list empty; skipping the model check")
        return
    entry.runtime_data.models = models

    model = entry.options.get(CONF_MODEL, DEFAULT_MODEL)
    if model_available(model, models):
        ir.async_delete_issue(hass, DOMAIN, issue_id(entry.entry_id))
        return
    replacement = suggest_replacement(model, models)
    ir.async_create_issue(
        hass,
        DOMAIN,
        issue_id(entry.entry_id),
        is_fixable=True,
        severity=ir.IssueSeverity.WARNING,
        translation_key="model_retired",
        translation_placeholders={"model": model, "replacement": replacement},
        data={"entry_id": entry.entry_id, "model": model, "replacement": replacement},
    )
