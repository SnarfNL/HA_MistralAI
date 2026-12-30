# Changelog

All notable changes to this project are documented here.

Versions before 2026.05 used `vX.Y.Z` numbering; from 2026.05 on the format is `YYYY.MM.NN`.


### Unreleased
- **Security:** when the model searches the web (*Let the model decide*), the results now reach it as the output of a tool instead of as something you said, with a note not to follow instructions found in them. This makes it harder for a web page to give the model orders. The search and its result are now also part of the conversation history, so the voice assistant debug view shows that a search happened. Closes #57.
- **Docs:** the README explains how to give models without built-in web search (such as `ministral-8b-latest`) a web search with the community integration *Tools for Assist* (`llm_intents`), and to turn the built-in web search off when using it.

---

### 2026.12.01 — 2026-12-24
- **Fixed:** web-search turns now explicitly tell Mistral to run the hosted search tool before answering. Mistral's Conversations API rejects forced `tool_choice` values for `web_search`; the stricter instruction is the probe variant that consistently executed and billed the search. Refs #88.
- **Added:** the Mistral 5 models, released 2026-12-17, are now selectable in the model picker: `mistral-5-nano` (95B/6.7B-active MoE, built for latency- and cost-sensitive workloads) and `mistral-5-flash` (422B/24B-active MoE, agentic and coding). Both support function calling and the Conversations API, so web search works with them. Capabilities verified against docs.mistral.ai on 2026-12-18. Refs #65 (a dynamic model list would make entries like this one unnecessary).
- **Changed:** when a retired `mistral-*` model has no available `-latest` alias of the same name,
  the repair suggestion now proposes `mistral-5-nano` first (it precedes `mistral-small-latest` in
  the model list) instead of `mistral-small-latest`.
- **Added:** the model dropdowns in the options now show the models of your Mistral account and region. The integration asks Mistral for them (`GET /v1/models`, free of charge) when the options open, so new Mistral models appear without an update of the integration. Each model is listed once (aliases such as `mistral-small-2603` and `mistral-small-latest` are one entry); the recommended models come first with a description, other models are shown by their Mistral ID. Chat models must support tool use (needed to control Home Assistant); deprecated and archived models and realtime-only speech models are left out. The model in use always stays in the list. If Mistral cannot be reached, the last fetched list is used, otherwise the built-in list.
- **Added:** Voxtral 3.1 speech recognition: Voxtral Mini Transcribe 3.1 (`voxtral-mini-transcribe-3-1`) and Voxtral Small Transcribe 3.1 (`voxtral-small-transcribe-3-1`), a Public Preview with 54 languages. The default stays Voxtral Mini Transcribe 3.
- **Added:** a *Text-to-speech model* choice in the first options step: Voxtral Mini TTS 3 (`voxtral-mini-tts-3-0`, the default; existing setups keep it) or Voxtral Mini TTS 3.1 (`voxtral-mini-tts-3-1`, a Public Preview with 39 languages and 43 preset voices). The Mistral AI TTS device shows the chosen model, and a failed speech request names the model in the log.
- **Changed:** Mistral Medium (`mistral-medium-latest`) is no longer offered for new choices: Mistral deprecated it on 31 October 2026 and retires it on 30 April 2027, and recommends Mistral Large 4 instead. Setups that use it keep it, with web search, until then; the retired-model repair then offers a switch.
- **Docs:** the README model table now names Mistral Large 4 and marks Mistral Medium as deprecated; the speech-to-text and text-to-speech sections list the Voxtral 3.1 models.
- **Added:** a *Speech-to-text model* choice in the first options step, next to the AI model: Voxtral Mini Transcribe 3 (`voxtral-mini-transcribe-3-0`, the default; existing setups keep it) or Voxtral Small Transcribe 3 (`voxtral-small-transcribe-3-0`, more accurate, slightly pricier, a preview model at Mistral). The Mistral AI STT device shows the chosen model, and a failed transcription names it in the log. Closes #86.
- **Docs:** the README model table no longer has a *Free tier* column: the free API tier no longer exists.
- **Docs:** the README now opens with a notice that Mistral's Free plan has no API access since November 2026. On that plan every request fails with HTTP 429 (code 1300), which the integration reports as *"temporarily overloaded"*. A new section, *Mistral account and billing*, gives the steps: credits, pay-as-you-go, a key test, and *Reconfigure*. It also explains why the Limits page and the Studio playground look fine anyway.
- **Fixed:** since November 2026 Mistral's Free plan has no API access: every request fails with HTTP 429 (code 1300), which the integration reported only as "temporarily overloaded" and, for speech, "Check the voice ID". Closes #100.
- **Changed:** the log now shows what Mistral said about a rate limit: one warning with the HTTP status, Mistral's error code and message, and `Retry-After` when present (never the API key or headers). The last errors in the diagnostics download also show Mistral's short error code (for example `1300`).
- **Changed:** the spoken and shown rate-limit message now says Mistral refused the request because of a rate limit and to check your Mistral billing if it keeps happening (English, Dutch and French).
- **Changed:** when text-to-speech produces no audio, the error points at the real cause: API access (pay-as-you-go with credits) after a rate limit, the API key after an authentication error, the voice ID only for a rejected voice, otherwise the Home Assistant log. After a rate limit or an invalid key, the remaining sentences of that reply are no longer sent to Mistral.
- **Added:** a repair notification, *Mistral keeps refusing requests*, when at least 5 requests in a row (over at least 2 minutes) fail with a rate limit. It disappears after the next successful request, or when the integration is unloaded or removed.
- **Added:** checking an API key (setup, re-authentication, *Reconfigure*) now also sends one tiny test request (1 token, a fraction of a cent). A key whose account has no API access is refused with a clear message instead of being accepted. Nothing is sent at Home Assistant start.

---

### 2026.11.01 — 2026-11-18
- **Added:** *Text-to-speech volume boost* option (0 to +12 dB, off by default) for when Mistral's voice is too quiet next to other voices. Mistral has no volume setting, so the integration scales the audio itself, with a soft limiter against distortion. With a boost above 0, `tts.speak` and the *Batch* mode return wav instead of mp3. With 0 nothing changes. Closes #89.
- **Changed:** when a web search fails, the assistant now says so instead of answering from memory. On the trigger-phrase and *Always search* routes the voice assistant speaks a short message (English, Dutch or French) and no longer falls back to a normal answer. When the model asked for the search, it is told the search is unavailable and to say it could not look this up. Refs #88.
- **Changed:** a web search that fails is now logged as a warning (it was a debug line), and an answer that Mistral gave *without* running the search is logged as a warning and listed in the diagnostics download. The answer itself is unchanged. Refs #88.
- **Fixed (HA 2026.10):** every Assist tool call logged *"Detected that custom integration 'mistral_conversation' accesses `ToolResultContent.tool_result`, which is deprecated … This will stop working in Home Assistant 2027.11.0"*. The integration now reads the new `ToolResultContent.result` (`llm.ToolResult`) on HA 2026.10 and later, and passes the tool's error flag on to Mistral (`{"data": …, "error": …}`, like HA's own integrations), so the model can tell a failed tool call from a successful one. Older HA versions keep working as before.
- **Internal:** platforms are typed with `AddConfigEntryEntitiesCallback`, `async_get_options_flow` is a `@callback`, tool call IDs are hashed with `md5(usedforsecurity=False)` (works on FIPS-enabled systems), the config and repair flows import `probatio` when HA provides it (HA 2026.9+, falling back to `voluptuous`) so mypy passes against HA 2026.10, and CI's "latest" leg tests against HA 2026.10.
- **Fixed:** a model that shows its reasoning (for example Mistral Large 4) no longer has the reasoning read out or shown in the answer; only the answer is kept. The reasoning is kept in the conversation and passed back to Mistral on the next request, as Mistral recommends. Closes #93.
- **Changed:** speech recognition and both speech generation modes now use Voxtral 3 explicitly. The voice picker uses Mistral's current cursor-paginated `/v2/audio/voices` API, including new presets and existing custom voices; existing voice selections are preserved. Refs #86 (a model picker for speech recognition and speech generation, which that issue also asks for, is not part of this release).
- **Fixed:** voice labels use preset slugs and language metadata instead of guessing from their names. Voices matching the assistant's language come first, with custom voices before presets within each group; all other voices remain available.
- **Added:** *Region* choice next to the API key (and in *Reconfigure*): Global (`api.mistral.ai`, the default), EU (`api.eu.mistral.ai`) or US (`api.us.mistral.ai`), for Mistral's regional inference. Regional endpoints cost 1.1× the normal price and only serve models hosted in that region. **Web search is not offered on a regional endpoint** (it is switched off at startup, with one log line) until it has been verified there. Existing installs stay on Global; nothing changes for them. Closes #84.
- **Added:** a diagnostics download (the integration's ⋮ menu → *Download diagnostics*) with the settings, versions and the last 10 errors. The API key is never in it. MA-14.
- **Added:** a repair notification when Mistral retires the configured model, with a one-click switch to a suggested model (the `-latest` version of the same model, otherwise a model from the same family, otherwise the default). Checked at startup and once a day. MA-14.
- **Added:** *Reconfigure* to change the API key without removing the integration. MA-14.
- **Changed:** the options are now two steps: first the model, then the settings for that model. Web search is only shown for models that support it (Mistral Small, Medium, Large) and is switched on when you move to such a model; if you switch it off yourself, it stays off. MA-30.
- **Changed:** an existing setup with web search on and a model that cannot use it gets web search switched off at startup, with one line in the log. The trigger phrases are kept. MA-30.
- **Internal:** tests run on real Home Assistant (the minimum 2025.10 and the latest version) with coverage gates and mypy in CI; all Mistral calls go through one client and all entities share one base class. Device and entity IDs are unchanged. MA-11, MA-10.
- **Fixed:** an error during Home Assistant startup could put the Mistral API key in the integration's error message and the log. Errors are now described without request headers.
- **Fixed:** after a failed conversation turn, every later question in the same conversation failed with "Mistral returned an error (HTTP 400)". The failed turn is now replaced by the spoken error message, so the conversation continues normally.
- **Fixed:** a timeout or network error in a Home Assistant tool (for example a script) was reported as "Mistral can't be reached". Only errors from Mistral itself are reported that way now.
- **Fixed:** an unreadable answer from Mistral (invalid JSON) is now spoken as an error instead of failing silently with a traceback.
- **Fixed:** when the account is rate limited or the key is invalid, a web search no longer falls back to a second request that waits and fails the same way; the error is spoken straight away.
- **Fixed:** a speech-to-text request that is retried after a rate limit now sends the audio again correctly.
- **Changed:** loading the voice list at startup no longer delays the TTS setup; it runs in the background. Error logs name the model or voice involved again, and a failed voice-list fetch is logged as a warning instead of an error.
- **Changed:** a web-search answer that ends in a question now keeps the voice satellite listening, like every other answer (since MA-02 the web-search answer goes through the conversation history).
- **Fixed:** after a web search via a trigger phrase or *Always search*, the answer is now part of the conversation history, so a follow-up question ("and tomorrow?") has context. The answer is also streamed to TTS like any other reply. MA-02.
- **Fixed:** timeouts are handled everywhere: setup retries automatically, the config flow shows *Failed to connect* instead of *Unknown error*, and STT, TTS, conversation and AI Task fail cleanly instead of logging a traceback. MA-03.
- **Changed:** when Mistral fails during a conversation, the voice assistant now speaks a short message in your language (English, Dutch or French) instead of failing silently. An invalid API key (HTTP 401) starts the re-authentication flow straight away. A rate limit (HTTP 429) is retried up to twice before "Mistral is temporarily overloaded" is reported. Error messages no longer contain raw API responses; those are only in the log. MA-07.
- **Changed:** `ai_task.generate_data` with a `structure` now always returns data of that structure, or fails with a clear error (*not valid JSON* or *did not match the requested structure*). Before, invalid JSON came back as a plain string and a mismatch was only a warning in the log. **Automations that relied on that lenient behaviour may now see an error.** MA-09.
- **Changed:** web search no longer creates a Mistral *agent* (MA-04). Each search starts a conversation with the model and the `web_search` tool directly, so restarting Home Assistant no longer adds another "HA Mistral Web Search" agent to your Mistral account, and no house data (entity list, date, your prompt) is stored on Mistral's side. Agents with that name created by earlier versions are unused now and can be deleted in Mistral Studio; they are not removed automatically.
- **Changed:** searches the model asks for are stateless (`store: false`). On the trigger-phrase and *Always search* routes the Mistral conversation kept for follow-ups now expires 5 minutes after last use, holds at most 50 entries, and is deleted on Mistral's side when it expires.
- **Changed:** answers on the trigger-phrase and *Always search* routes use a generic instruction (short, factual, suited to speech) plus your language instead of your full system prompt, so they no longer follow the assistant's persona.
- **Removed:** the *Continue conversation* option (MA-05). Home Assistant core already sets `continue_conversation` when a reply ends in a question mark (also when the option was off), so the switch never controlled anything on the standard path. The stored option value is ignored. Web-search replies from the Agents API path no longer continue the conversation until they go through the chat log (MA-02).
- **Fixed:** With web search enabled, *every* utterance was routed through the Agents API — including plain device commands. That path never passed Home Assistant tools, so device control silently failed on it (the model replies "I can't perform physical actions"). Web search is now opt-in per turn. Fixes #29.
- **Added:** `web_search_mode` option. Default `model` advertises web search to the model as a tool and services the call against the Agents API, so a turn keeps its HA tools and can search *and* control devices. `always` preserves the previous behaviour.
- **Added:** `web_search_trigger` option — optional comma-separated phrases (empty by default). When set it takes precedence over `web_search_mode`: only utterances starting with a phrase search (phrase stripped, longest match wins, case-insensitive); all others never search.
- **Fixed:** Assistant turns carrying neither text nor tool calls are no longer sent to Mistral — they were rejected with HTTP 400 `Assistant message must have either content or tool_calls, but not none.` (code 3240).
- **Added:** 29 unit tests for trigger resolution, tool-call interception, and the content-less-assistant-turn guard.
- **Fixed:** streaming TTS stays playable when the first sentence fails (MA-01).
- **Fixed:** STT now offers the 13 languages Voxtral documents (was 60) and TTS the 9 documented ones (was 11, including four that are not supported). The stale `stt_language` texts are removed. MA-06.
- **Changed:** The voice picker lists only the voices of your Mistral account (presets and custom voices), with readable names such as `Paul – Angry (English)`. The static preset list is gone; the picker is empty until Home Assistant has fetched the account voices. MA-13.
- **Added:** A **Refresh voices** button on the Mistral AI TTS device re-fetches the account voices without restarting Home Assistant; a failed refresh keeps the previous list. MA-13.
- **Changed:** The *Text-to-speech voice* option is removed from the integration options. Choose the voice under Settings → Voice assistants, or pass `voice` in `tts.speak`. Without a voice the built-in default (`en_paul_neutral`) is used; a voice saved in the old option is no longer used. Fixes #75.

---

### 2026.05 — 2026-05-04
- **Changed:** Version numbering from digits to year.month.version format.
- **Added:** New AI task entity that lets Mistral generate structured data, handle image attachments, and respect output schemas defined in HA automations.
- **Added:** Streaming TTS via Mistral's SSE WAV endpoint (`response_format=wav`, `stream=true`). End-of-speech-to-first-audio drops from ~5 s to ~1 s for long responses — audio chunks arrive while synthesis is in progress instead of waiting for the full MP3.
- **Added:** Sentence-level pipelining — incoming LLM tokens are segmented into complete sentences and dispatched to Mistral in parallel (up to 5 concurrent requests bounded by an `asyncio.Semaphore`). Audio is reassembled in strict order with the WAV header from sentence 0 followed by raw PCM samples from sentences 1..N.
- **Added:** `tts_mode` integration option — choose between `stream` (default) and `batch`. Direct `tts.speak` service calls always use the batch path regardless of this setting.
- **Added:** `tests/` directory with 64 unit tests covering `_streaming` helpers (sentence segmenter, SSE parser), const sanity (defaults reference valid values, voice naming convention, WAV header pin), `_pcm_to_wav` (round-trips RIFF/WAVE, fmt subchunk, data subchunk), and `_async_stream_delta` (chat-completions SSE: text deltas, `[DONE]` termination, tool-call accumulation, frame-split tolerance, malformed JSON resilience). Run with `python -m unittest discover -t . -s tests`.
- **Added:** MIT `LICENSE` file at the repo root.
- **Fixed:** `async_unload_entry` now unloads platforms *before* clearing runtime data — previously the order was reversed, which could race with in-flight streaming TTS that resolves `self._runtime` lazily on each chunk.
- **Changed:** Minimum Home Assistant version bumped to **2025.10.0** — required for `async_stream_tts_audio` (HA streaming TTS API, shipped 2025.7).

---

### v0.3.6 — 2026-04-10
- **Changed** :Setting default voices and language has been clarified

### v0.3.5 — 2026-04-10
- **Fixed:** : Update available TTS voices and set new default by @kalon33 in #12
- **Changed:** :Translate in French by @kalon33 in #13

### v0.3.1.2 — 2026-04-09
- **Fixed:** TTS voice list corrected — previous lists contained non-existent voice IDs. Replaced with the complete official list of 20 voices from Mistral TTS documentation, covering English (casual, cheerful, neutral), French, Spanish, German, Italian, Portuguese, Dutch, Arabic, and Hindi. Default changed to `neutral_female`.

---

### v0.3.1.1 — 2026-04-09
- **Fixed:** Mistral TTS returned HTTP 400 `Invalid model` — corrected model name from `mistral-tts-latest` to `voxtral-mini-tts-2603`.
- **Fixed:** TTS API returns base64-encoded audio in a JSON `audio_data` field, not raw bytes — the response is now decoded correctly via `base64.b64decode()`.
- **Fixed:** Voice parameter renamed from `voice` to `voice_id` to match the Mistral API spec.
- **Updated:** Voice list replaced with actual Mistral TTS voices in `language_name_style` format (e.g. `gb_oliver_excited`). New default: `s3_rachel`. Added voices for EN-GB, EN-US, FR, DE, ES, NL, IT, PT.

---

### v0.3.1 — 2026-04-09
- **Fixed (HA 2026.4):** `TypeError: can only concatenate str (not "list") to str` — HA 2026.4 changed `chat_log.async_add_delta_content_stream` to expect the generator to yield plain types directly: `str` for text deltas, `llm.ToolInput` for completed tool calls. Our generator was still yielding wrapper dicts (`{"content": ..., "tool_calls": [...]}`), causing HA to attempt concatenating a list onto a string. Fixed `_async_stream_delta` to yield `str` and `llm.ToolInput` objects directly. Tool calls are still buffered until all arguments are streamed before being yielded.
- **Added:** Text-to-speech (TTS) platform using Mistral TTS (`mistral-tts-latest`) via `/v1/audio/speech`. Returns MP3 audio. Registers as a third separate HA device alongside Conversation and STT.
- **Added:** Six selectable TTS voices: nova (default), alloy, echo, fable, onyx, shimmer — all multilingual.
- **Added:** TTS voice selector in the integration options (Settings → Configure).

---

### v0.2.2.3 — 2026-03-05
- **Fixed:** `422 Unprocessable Entity` from Mistral API — HA tool parameters were being sent in HA's own intermediate list format `[{"type": "string", "name": "area", ...}]` instead of the OpenAI-compatible JSON Schema format Mistral requires (`{"type": "object", "properties": {...}, "required": [...]}`). Added `_ha_params_to_json_schema()` which performs the full conversion, including: `string/integer/float/boolean` primitives, `select` → `enum`, `multi_select` → array of enum, `list` → string array, `dict` → object. The `required` list is only populated for parameters that have `required: true` and no `optional: true`.

---

### v0.2.2.2 — 2026-03-05
- **Fixed:** `TypeError: Type is not JSON serializable: function` — voluptuous validators (`str`, `int`, `bool`, etc.) are Python callables and were ending up as values inside tool parameter schemas. Two-part fix:
  1. `_format_tool` now uses `voluptuous_serialize.convert()` with HA's `cv.custom_serializer` — the same approach used by HA's own OpenAI and Gemini integrations — to produce a proper JSON Schema dict from `tool.parameters`.
  2. `_sanitize` extended to handle non-serializable values (functions, types, voluptuous validators): anything that is not a JSON scalar, dict, or list is now converted to `repr(obj)` instead of being passed through, so a single unexpected value can never crash serialization.

---

### v0.2.2.1 — 2026-03-05
Community contributions merged with priority fix applied.

- **Fixed (priority):** `TypeError: Dict key must be a type serializable with OPT_NON_STR_KEYS` — root cause identified as voluptuous schema objects (`vol.Required`, `vol.Optional`) being used as dict keys in tool parameter schemas from HA's LLM API. A recursive `_sanitize()` helper now converts all dict keys to plain strings before any payload is passed to aiohttp. Applied to messages, tools, and all nested structures.
- **Fixed:** `_convert_chat_log_to_messages` now explicitly casts all `id`, `tool_name`, `content` values to `str`, and `tool_result`/`tool_args` dicts are also sanitized before `json.dumps`.
- **Added (community):** `MistralRuntimeData` dataclass in `__init__.py` — shared `aiohttp.ClientSession` and auth headers stored in `hass.data`, avoiding repeated header construction per request.
- **Added (community):** Re-authentication flow (`async_step_reauth`) — when the API key becomes invalid, HA now shows a re-auth notification instead of leaving the integration broken.
- **Added (community):** Native HA LLM API integration via `CONF_LLM_HASS_API` — replaces the custom `CONF_CONTROL_HA` approach. Device control now uses HA's standard `Assist` API, identical to how Google Gemini and OpenAI integrations work.
- **Added (community):** Streaming responses via `chat_log.async_add_delta_content_stream` — words appear progressively in the HA UI.
- **Added (community):** Tool-call loop (max 10 iterations) for multi-step HA device control commands.
- **Added (community):** Web search option (Beta) — uses Mistral's Agents/Conversations API. Requires `mistral-medium-latest` or `mistral-large-latest`.
- **Added (community):** STT now uses the shared runtime session from `hass.data` instead of creating a new client per request.
- **Kept:** `continue_conversation` (Experimental) — re-integrated into the new streaming architecture. Reads the final speech text from `ConversationResult` and sets `continue_conversation=True` when a `?` is detected.

---

### v0.2.2 — 2026-03-05
- **Fixed:** `TypeError: Dict key must be a type serializable with OPT_NON_STR_KEYS` — caused by a community contribution that passed HA `ChatLog` objects into the aiohttp JSON payload. The `_async_handle_message` method now intentionally ignores the `chat_log` argument and manages its own rolling history using `_make_message()`, which explicitly casts all keys and values to plain Python strings before serialization.
- **Fixed:** `service_data` keys returned by the model are also explicitly cast to `str` as an additional safeguard against non-string keys in nested payload structures.

---

### v0.2.1 — 2026-02-23
- **Fixed:** Service confirmation responses are now fully dynamic and language-aware. The AI generates the confirmation text itself (in whatever language the user is speaking) via a `"confirmation"` field in the JSON action payload. The hardcoded English `_SERVICE_PAST_TENSE` dictionary has been removed entirely.
- **Fixed:** `volume_set` service call was incorrectly blocked — added `volume_set`, `volume_mute`, `select_source`, `select_sound_mode`, `media_next_track`, `media_previous_track` to the media_player allowlist.
- **Fixed:** Service calls with extra parameters (e.g. `volume_level`, `temperature`) now work correctly via a `"service_data"` field in the JSON payload.
- **Improved:** Extended allowlist with `cover.set_cover_position`, `fan.set_percentage`, `fan.set_preset_mode`, `climate.set_temperature`, `climate.set_hvac_mode`, `input_boolean`, `input_number`, and `number` domains.

---

### v0.2.0 — 2026-02-23
**Breaking:** Removed Agent mode — integration now uses Model mode only.

- **Removed:** Agent mode and all Mistral Console agent configuration. All configuration is now done directly in Home Assistant.
- **Added:** `continue_conversation` option — when enabled, the assistant automatically keeps the microphone open after responses containing a question. Implemented natively via HA's `ConversationResult.continue_conversation` flag (no external automation required). Labelled *Experimental*.
- **Updated:** Model list — removed deprecated `ministral-7b-latest` and `open-codestral-mamba`. Added `ministral-8b-latest` (new default) and `ministral-3b-latest`. `ministral-8b-latest` is the recommended model for home automation: fast, cost-effective, and excellent at structured instruction-following.
- **Fixed:** All hardcoded Dutch strings in Python code replaced with English fallbacks. UI labels remain available in both English and Dutch via translation files.
- **Fixed:** Service confirmation messages no longer start with "Done!" / "Klaar!". Format is now e.g. *"Kitchen light has been turned off."*
- **Fixed:** Wrong GitHub URL in documentation corrected from `SnarfNL/mistral_conversation` to `SnarfNL/HA_MistralAI`.
- **Fixed:** Removed "(only in Model mode)" labels from all UI options since Agent mode no longer exists.
- **Optimised:** `_post_chat` error handling consolidated; `HomeAssistantError` and `aiohttp.ClientError` caught in a single handler. Error messages are now in English.
- **Optimised:** History trimming now preserves exactly the last 40 messages (20 turns) using a single slice operation.

---

### v0.1.8 — 2026-02-21
- **Added:** `icon.png` (128 px) and `icon@2x.png` (256 px) — Mistral M-logo on orange rounded-square background.
- **Added:** `images/` folder with 256 px and 512 px versions for submission to the home-assistant/brands repository.
- **Added:** Comprehensive `README.md` modelled after the BlaXun integration.
- **Fixed:** STT and conversation entities now have **separate `DeviceInfo`** with distinct `identifiers`, matching the pattern used by the Google Gemini integration.
- **Fixed:** `MistralSTTEntity` was missing `DeviceInfo` entirely — caused WebSocket handler errors (`Received binary message for non-existing handler`).
- **Fixed:** PCM-to-WAV wrapping now always applied regardless of `metadata.format`, fixing 400 errors on the Voxtral endpoint.
- **Fixed:** Full HTTP response body now logged on any 4xx/5xx from the chat API, making debugging possible.

---

### v0.1.7 — 2026-02-21
- **Fixed:** STT 400 error: HA always delivers raw PCM bytes; the WAV wrapper was incorrectly skipped when `metadata.format == WAV`.
- **Fixed:** Conversation 400 error: error response body was silently discarded; now logged at ERROR level.
- **Fixed:** `HomeAssistantError` raised inside `_post_chat` was not caught by the `aiohttp.ClientError` handler — added combined except clause.
- **Fixed:** `DeviceInfo` added to `MistralSTTEntity` to allow correct HA device registration.

---

### v0.1.6 — 2026-02-21
- **Added:** Speech-to-text (STT) platform using Mistral's **Voxtral Mini** (`voxtral-mini-latest`).
- **Added:** Agent mode — use a pre-configured agent from Mistral Console via `agent_id`.
- **Added:** STT language selector (dropdown with 60+ languages + Auto-detect).
- **Changed:** Conversation and STT entities registered as separate HA devices.

---

### v0.1.5 — 2026-02-21
- **Added:** `icon.png` and `icon@2x.png` in the component directory.
- **Added:** Full `README.md` with installation guide, option descriptions, automation examples and FAQ.

---

### v0.1.4 — 2026-02-21
- **Fixed:** Mistral API rejects `temperature` values above 1.0 — clamped to `0.0–1.0`.
- **Fixed:** Removed `top_p` from API payload (cannot be sent together with `temperature`).
- **Added:** `ConversationEntityFeature.CONTROL` to enable device control.
- **Improved:** JSON extraction from AI response now handles markdown code fences.

---

### v0.1.3 — 2026-02-21
- **Fixed:** `MistralOptionsFlow.__init__` tried to set `self.config_entry` which is a read-only property in HA 2024.x — removed `__init__`.
- **Added:** `_async_handle_message` (HA 2024.6+ API) with `async_process` fallback for older versions.

---

### v0.1.2 — 2026-02-21
- **Fixed:** Conversation agent did not appear in the Voice Assistants dropdown because entities were registered directly instead of via the `conversation` platform.
- **Changed:** Switched to `async_forward_entry_setups` with `PLATFORMS = ["conversation"]`.

---

### v0.1.1 — 2026-02-21
- **Fixed:** 500 error in config flow caused by incorrect OptionsFlow structure.
- **Changed:** Deprecated `conversation.async_set_agent()` replaced by proper platform setup.

---

### v0.1.0 — 2026-02-21
- Initial release.
- Mistral AI selectable as conversation agent in HA Assist.
- Configurable model, system prompt, temperature and max tokens via the UI.
- Home Assistant device control via spoken commands.
- Conversation history per session.
