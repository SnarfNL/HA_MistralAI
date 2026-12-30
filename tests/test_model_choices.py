"""Model dropdowns built from the account's model list (GET /v1/models)."""
from __future__ import annotations

from typing import Any

import pytest

from custom_components.mistral_conversation._models import (
    chat_model_choices,
    is_stt_model,
    is_tts_model,
    reasoning_choices,
    reasoning_efforts,
    reasoning_params,
    stt_model_choices,
    tts_model_choices,
)
from custom_components.mistral_conversation.const import (
    CHAT_MODELS,
    STT_MODELS,
    TTS_MODELS,
)

CHAT = {"completion_chat": True, "function_calling": True}


def _card(model_id: Any, *aliases: str, **fields: Any) -> dict[str, Any]:
    return {"id": model_id, "aliases": list(aliases), **fields}


def test_aliases_of_one_model_are_shown_once_by_our_name() -> None:
    models = [
        _card("mistral-small-2603", "mistral-small-latest", capabilities=CHAT),
        _card("mistral-small-latest", "mistral-small-2603", capabilities=CHAT),
        _card("mistral-small-4-0-26-03", "mistral-small-2603", capabilities=CHAT),
    ]
    assert chat_model_choices(models, "mistral-small-latest") == ["mistral-small-latest"]


def test_unknown_model_is_shown_by_its_latest_alias_else_the_shortest_id() -> None:
    models = [
        _card("codestral-2508", "codestral-latest", capabilities=CHAT),
        _card("mistral-6-0-mini", "mistral-6-mini", capabilities=CHAT),
    ]
    assert chat_model_choices(models, "codestral-latest") == [
        "codestral-latest",
        "mistral-6-mini",
    ]


def test_our_models_come_first_in_our_order_then_the_rest_by_name() -> None:
    models = [
        _card("zeta-1", capabilities=CHAT),
        _card("alpha-1", capabilities=CHAT),
        _card("mistral-large-2512", "mistral-large-latest", capabilities=CHAT),
        _card("ministral-3b-2512", "ministral-3b-latest", capabilities=CHAT),
    ]
    assert chat_model_choices(models, "alpha-1") == [
        "ministral-3b-latest",
        "mistral-large-latest",
        "alpha-1",
        "zeta-1",
    ]


def test_chat_models_need_tool_use() -> None:
    models = [
        _card("tools-1", capabilities=CHAT),
        _card("no-tools-1", capabilities={"completion_chat": True}),
        _card("embed-1", capabilities={"embedding": True}),
        _card("odd-1", capabilities="yes"),
        _card("bare-1"),
    ]
    assert chat_model_choices(models, "tools-1") == ["tools-1"]


def test_deprecated_and_archived_models_are_left_out() -> None:
    models = [
        _card("old-1", capabilities=CHAT, deprecation="2026-10-31T00:00:00Z"),
        _card("ft:old:1", capabilities=CHAT, archived=True),
        _card("new-1", capabilities=CHAT, deprecation=None, archived=False),
    ]
    assert chat_model_choices(models, "new-1") == ["new-1"]


def test_current_model_is_always_in_the_list() -> None:
    models = [_card("new-1", capabilities=CHAT)]
    assert chat_model_choices(models, "gone-1") == ["new-1", "gone-1"]
    assert chat_model_choices(None, "gone-1") == [*CHAT_MODELS, "gone-1"]


def test_no_model_of_a_kind_falls_back_to_the_built_in_list() -> None:
    models = [_card("new-1", capabilities=CHAT)]
    assert stt_model_choices(models, STT_MODELS[0]) == STT_MODELS
    assert tts_model_choices(models, TTS_MODELS[0]) == TTS_MODELS
    assert chat_model_choices([], CHAT_MODELS[0]) == CHAT_MODELS


def test_entries_without_a_usable_id_are_ignored() -> None:
    models = [
        _card(None, capabilities=CHAT),
        _card("", capabilities=CHAT),
        {"aliases": "x", "id": 5, "capabilities": CHAT},
        _card("new-1", "", capabilities=CHAT),
    ]
    assert chat_model_choices(models, "new-1") == ["new-1"]


def test_stt_models_must_take_a_whole_recording() -> None:
    caps = {"audio_transcription": True}
    assert is_stt_model(
        _card("a", capabilities=caps, audio_transcription_capabilities={"modes": ["offline"]})
    )
    assert is_stt_model(
        _card(
            "b",
            capabilities={**caps, "audio_transcription_realtime": True},
            audio_transcription_capabilities={"modes": ["offline", "realtime"]},
        )
    )
    assert is_stt_model(_card("c", capabilities=caps))
    assert not is_stt_model(
        _card("d", capabilities=caps, audio_transcription_capabilities={"modes": ["realtime"]})
    )
    # Without a list of modes, the realtime flag decides.
    assert not is_stt_model(
        _card("e", capabilities={**caps, "audio_transcription_realtime": True})
    )
    assert not is_stt_model(_card("f", capabilities={"audio_transcription_realtime": True}))


def test_tts_models_must_speak_mp3_and_wav() -> None:
    caps = {"audio_speech": True}
    both = {"modes": ["offline"], "response_formats": ["mp3", "wav", "pcm"]}
    assert is_tts_model(_card("a", capabilities=caps, audio_speech_capabilities=both))
    assert is_tts_model(_card("b", capabilities=caps))
    assert is_tts_model(
        _card("c", capabilities=caps, audio_speech_capabilities={"response_formats": []})
    )
    assert not is_tts_model(
        _card("d", capabilities=caps, audio_speech_capabilities={"response_formats": ["mp3"]})
    )
    assert not is_tts_model(
        _card("e", capabilities=caps, audio_speech_capabilities={"modes": ["realtime"]})
    )
    assert not is_tts_model(_card("f", capabilities={"audio_transcription": True}))


# ---------------------------------------------------------------------------
# Reasoning effort (#114)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["mistral-6-0-nano", "mistral-6-nano"])
def test_reasoning_efforts_come_from_the_account_for_id_and_alias(name: str) -> None:
    models = [
        _card("other", reasoning_efforts=["max"]),
        _card("mistral-6-0-nano", "mistral-6-nano", reasoning_efforts=["low", "xhigh"]),
    ]
    assert reasoning_efforts(name, models) == ["low", "xhigh"]


def test_reasoning_efforts_of_the_account_win_over_the_built_in_list() -> None:
    models = [_card("mistral-5-nano", reasoning_efforts=["low", "medium"])]
    assert reasoning_efforts("mistral-5-nano", models) == ["low", "medium"]
    # Empty: the model takes no such setting.
    models = [_card("mistral-5-nano", reasoning_efforts=[])]
    assert reasoning_efforts("mistral-5-nano", models) == []


@pytest.mark.parametrize(
    "models",
    [
        None,
        [],
        [_card("mistral-5-nano")],
        [_card("mistral-5-nano", reasoning_efforts=None)],
        [_card("ministral-8b-latest", reasoning_efforts=["max"])],
    ],
)
def test_reasoning_efforts_fall_back_to_the_built_in_list(models: Any) -> None:
    assert reasoning_efforts("mistral-5-nano", models) == ["low", "high", "max"]
    assert reasoning_efforts("some-fine-tune", models) == []


def test_reasoning_efforts_skip_odd_values() -> None:
    models = [_card("m", reasoning_efforts=["low", None, 3, "", "high"])]
    assert reasoning_efforts("m", models) == ["low", "high"]


@pytest.mark.parametrize("models", [None, [_card("m", reasoning_efforts=["low"])]])
def test_reasoning_params_send_only_a_chosen_effort(models: Any) -> None:
    assert reasoning_params({"model": "m"}, models) == {}
    assert reasoning_params({"model": "m", "reasoning_effort": "default"}, models) == {}
    assert reasoning_params({"model": "m", "reasoning_effort": "low"}, models) == {
        "reasoning_effort": "low"
    }


def test_reasoning_params_leave_out_a_value_the_model_no_longer_accepts() -> None:
    """A -latest name moved to a model with other values."""
    options = {"model": "mistral-large-latest", "reasoning_effort": "medium"}
    old = [_card("mistral-large-4-0", "mistral-large-latest")]
    assert reasoning_params(options, old) == {"reasoning_effort": "medium"}
    new = [
        _card("large-5", "mistral-large-latest", reasoning_efforts=["low", "high", "max"])
    ]
    assert reasoning_params(options, new) == {}


def test_reasoning_choices_keep_the_saved_value_while_the_list_is_unknown() -> None:
    options = {"model": "glm-5-4", "reasoning_effort": "low"}
    assert reasoning_choices("glm-5-4", None, options) == ["default", "low"]
    # Another model, or an account that says otherwise: not kept.
    assert reasoning_choices("other", None, options) == []
    known = [_card("glm-5-4", reasoning_efforts=[])]
    assert reasoning_choices("glm-5-4", known, options) == []
