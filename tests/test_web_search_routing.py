"""Tests for web-search routing.

Covers the two pure pieces of the routing decision:

* ``_resolve_trigger`` — optional trigger-phrase matching and query stripping.
* ``_mark_external_search`` — marking the synthetic ``web_search`` tool call as
  external, so HA's ``chat_log`` records it without executing it.

Plus ``_web_search_tool_def`` (shape of the advertised tool) and the
``_convert_chat_log_to_messages`` guard that drops content-less assistant turns
left behind by a dropped call.
"""
from __future__ import annotations

import unittest
from collections.abc import AsyncIterator
from typing import Any

from homeassistant.components import conversation as ha_conversation
from homeassistant.helpers import llm

from custom_components.mistral_conversation.const import WEB_SEARCH_TOOL_NAME
from custom_components.mistral_conversation.conversation import (
    _convert_chat_log_to_messages,
    _mark_external_search,
    _resolve_trigger,
    _web_search_tool_def,
)


class ResolveTriggerTests(unittest.TestCase):
    """``_resolve_trigger`` matches phrases and strips them from the query."""

    def test_empty_trigger_never_matches(self) -> None:
        self.assertEqual(_resolve_trigger("zoek op het weer", ""), (False, "zoek op het weer"))

    def test_whitespace_only_trigger_never_matches(self) -> None:
        self.assertEqual(_resolve_trigger("anything", "  ,  , "), (False, "anything"))

    def test_simple_match_strips_phrase(self) -> None:
        self.assertEqual(_resolve_trigger("zoek op het weer", "zoek op"), (True, "het weer"))

    def test_non_match_returns_text_unchanged(self) -> None:
        self.assertEqual(
            _resolve_trigger("zet de lamp aan", "zoek op, google"),
            (False, "zet de lamp aan"),
        )

    def test_case_insensitive(self) -> None:
        self.assertEqual(_resolve_trigger("ZOEK OP het weer", "zoek op"), (True, "het weer"))

    def test_leading_whitespace_ignored(self) -> None:
        self.assertEqual(_resolve_trigger("   zoek op iets", "zoek op"), (True, "iets"))

    def test_colon_after_phrase_stripped(self) -> None:
        self.assertEqual(_resolve_trigger("google: het weer", "google"), (True, "het weer"))

    def test_multiple_phrases_any_matches(self) -> None:
        trigger = "zoek op, zoek online, google"
        self.assertEqual(_resolve_trigger("google het weer", trigger), (True, "het weer"))
        self.assertEqual(_resolve_trigger("zoek online iets", trigger), (True, "iets"))

    def test_longest_match_wins(self) -> None:
        """A specific phrase must beat a prefix of itself."""
        self.assertEqual(
            _resolve_trigger("zoek online het weer", "zoek, zoek online"),
            (True, "het weer"),
        )

    def test_phrase_only_utterance_yields_empty_query(self) -> None:
        """Caller must treat this as 'no usable query' rather than searching ''."""
        self.assertEqual(_resolve_trigger("google", "google"), (True, ""))

    def test_phrase_must_be_at_start(self) -> None:
        self.assertEqual(
            _resolve_trigger("kun je google gebruiken", "google"),
            (False, "kun je google gebruiken"),
        )

    def test_phrases_are_trimmed(self) -> None:
        self.assertEqual(_resolve_trigger("google iets", "  google  "), (True, "iets"))


class WebSearchToolDefTests(unittest.TestCase):
    """The advertised tool must be a plain function tool Mistral accepts."""

    def test_is_function_type(self) -> None:
        self.assertEqual(_web_search_tool_def()["type"], "function")

    def test_name_matches_constant(self) -> None:
        self.assertEqual(
            _web_search_tool_def()["function"]["name"], WEB_SEARCH_TOOL_NAME
        )

    def test_requires_query_parameter(self) -> None:
        params = _web_search_tool_def()["function"]["parameters"]
        self.assertIn("query", params["properties"])
        self.assertEqual(params["required"], ["query"])

    def test_description_warns_off_device_control(self) -> None:
        """The description is the only steering signal the model gets."""
        desc = _web_search_tool_def()["function"]["description"].lower()
        self.assertIn("home", desc)


def _call(tool_name: str, tool_args: Any, call_id: str = "call-1") -> llm.ToolInput:
    return llm.ToolInput(id=call_id, tool_name=tool_name, tool_args=tool_args)


class MarkExternalSearchTests(unittest.IsolatedAsyncioTestCase):
    """``_mark_external_search`` keeps HA from executing our synthetic tool."""

    @staticmethod
    async def _gen(items: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
        for item in items:
            yield item

    async def _run(
        self, items: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], list[llm.ToolInput]]:
        searches: list[llm.ToolInput] = []
        out = [d async for d in _mark_external_search(self._gen(items), searches)]
        return out, searches

    async def test_non_tool_deltas_pass_through(self) -> None:
        items = [{"role": "assistant"}, {"content": "hallo"}]
        out, searches = await self._run(items)
        self.assertEqual(out, items)
        self.assertEqual(searches, [])

    async def test_web_search_call_is_marked_external_and_collected(self) -> None:
        call = _call(WEB_SEARCH_TOOL_NAME, {"query": "tour 2026"})
        out, searches = await self._run([{"role": "assistant"}, {"tool_calls": [call]}])
        expected = llm.ToolInput(
            id="call-1",
            tool_name=WEB_SEARCH_TOOL_NAME,
            tool_args={"query": "tour 2026"},
            external=True,
        )
        self.assertEqual(out, [{"role": "assistant"}, {"tool_calls": [expected]}])
        self.assertEqual(searches, [expected])

    async def test_other_tool_calls_are_preserved(self) -> None:
        keep = _call("HassTurnOn", {"name": "tafellamp"})
        out, searches = await self._run([{"tool_calls": [keep]}])
        self.assertEqual(out, [{"tool_calls": [keep]}])
        self.assertFalse(out[0]["tool_calls"][0].external)
        self.assertEqual(searches, [])

    async def test_mixed_delta_marks_only_the_web_search(self) -> None:
        ha_tool = _call("HassTurnOn", {"name": "tafellamp"}, "call-1")
        search = _call(WEB_SEARCH_TOOL_NAME, {"query": "weer"}, "call-2")
        out, searches = await self._run([{"tool_calls": [ha_tool, search]}])
        self.assertEqual(len(out), 1)
        self.assertEqual(
            [(tc.id, tc.external) for tc in out[0]["tool_calls"]],
            [("call-1", False), ("call-2", True)],
        )
        self.assertEqual([s.id for s in searches], ["call-2"])

    async def test_query_is_stripped(self) -> None:
        _, searches = await self._run(
            [{"tool_calls": [_call(WEB_SEARCH_TOOL_NAME, {"query": "  weer  "})]}]
        )
        self.assertEqual(searches[0].tool_args, {"query": "weer"})

    async def test_call_without_usable_query_is_dropped(self) -> None:
        for args in ({}, {"query": "   "}, {"query": 5}, "not-a-dict"):
            with self.subTest(args=args):
                out, searches = await self._run(
                    [{"tool_calls": [_call(WEB_SEARCH_TOOL_NAME, args)]}]
                )
                # Suppressed entirely: chat_log rejects empty tool_calls.
                self.assertEqual(out, [])
                self.assertEqual(searches, [])

    async def test_only_the_first_search_is_kept(self) -> None:
        """A call that never gets a result would invalidate the message."""
        out, searches = await self._run(
            [
                {"tool_calls": [_call(WEB_SEARCH_TOOL_NAME, {"query": "a"}, "call-1")]},
                {"tool_calls": [_call(WEB_SEARCH_TOOL_NAME, {"query": "b"}, "call-2")]},
            ]
        )
        self.assertEqual(len(out), 1)
        self.assertEqual([s.id for s in searches], ["call-1"])

    async def test_delta_metadata_preserved(self) -> None:
        keep = _call("HassTurnOn", {})
        out, _ = await self._run([{"role": "assistant", "tool_calls": [keep]}])
        self.assertEqual(out[0]["role"], "assistant")


class _Content:
    """Base for chat_log content stubs (the real classes are stub types)."""

    def __init__(self, **kwargs: Any) -> None:
        for key, value in kwargs.items():
            setattr(self, key, value)


class _ChatLog:
    def __init__(self, content: list[Any]) -> None:
        self.content = content


def _assistant(content: str | None, tool_calls: Any = None) -> Any:
    return ha_conversation.AssistantContent(
        agent_id="conversation.test", content=content, tool_calls=tool_calls
    )


def _user(content: str) -> Any:
    return ha_conversation.UserContent(content=content)


class ConvertChatLogEmptyAssistantTests(unittest.TestCase):
    """Content-less assistant turns must not reach the Mistral payload.

    A dropped web_search call leaves an assistant turn with no text and no
    surviving tool calls. Sending it yields HTTP 400 "Assistant message must
    have either content or tool_calls, but not none." (code 3240).
    """

    def test_empty_assistant_turn_is_skipped(self) -> None:
        chat_log = _ChatLog([_user("wie won de tour"), _assistant(None, None)])
        messages = _convert_chat_log_to_messages(chat_log)
        self.assertEqual(messages, [{"role": "user", "content": "wie won de tour"}])

    def test_empty_string_assistant_turn_is_skipped(self) -> None:
        chat_log = _ChatLog([_user("hoi"), _assistant("", None)])
        messages = _convert_chat_log_to_messages(chat_log)
        self.assertEqual(len(messages), 1)

    def test_assistant_turn_with_text_is_kept(self) -> None:
        chat_log = _ChatLog([_user("hoi"), _assistant("hallo", None)])
        messages = _convert_chat_log_to_messages(chat_log)
        self.assertEqual(messages[-1], {"role": "assistant", "content": "hallo"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
