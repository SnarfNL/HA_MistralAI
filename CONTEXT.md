# CONTEXT.md

Shared vocabulary for HA_MistralAI. Use these terms consistently in code, issues,
PRs and conversations with agents. Dutch equivalents in brackets are aliases for
the maintainer, who sometimes talks to agents in Dutch; the repo itself is English.

## Home Assistant side

- **Assist** — Home Assistant's voice/text assistant framework. Users talk to Assist; Assist hands the text to a *conversation agent*.
- **Voice pipeline** [spraakpipeline] — the chain wake word → STT → conversation agent → TTS, configured under *Settings → Voice assistants*. One pipeline per assistant.
- **Satellite** [satelliet] — a physical voice device (ESPHome/Voice PE, Wyoming) that streams audio to a pipeline and plays the TTS reply.
- **Conversation agent** [gespreksagent] — the entity that turns user text into a reply. In this integration: `MistralConversationEntity`.
- **Chat log** — HA's per-conversation history object (`conversation.ChatLog`). Source of truth for messages sent to Mistral. Identified by `conversation_id`.
- **Delta stream** — the async generator of dicts fed to `chat_log.async_add_delta_content_stream` (`{"role"}`, `{"content"}`, `{"tool_calls"}`).
- **LLM API** — HA's tool layer (e.g. "Assist") that exposes entities and intents to the model as *tools*. Selected in the option *Control Home Assistant*.
- **Tool / tool call** [tool-aanroep] — a function the model asks to run. *HA tools* are executed by HA; an *external tool call* (`ToolInput(external=True)`) is executed by the provider or by this integration (web search).
- **Exposed entity** [gedeelde entiteit] — an entity the user has made visible to Assist; only these may be controlled or named to the model.
- **AI Task** — HA's non-conversational LLM entity (`ai_task.generate_data`, later `generate_image`), used from automations.
- **Config entry** — one configured instance of the integration (holds the API key). **Options** are its editable settings. **Subentry** — a child configuration under a config entry (planned: one per conversation agent / AI Task, MA-12).
- **Runtime data** — per-entry objects created at setup (the Mistral client, the last errors, caches), in `entry.runtime_data` (MA-10).
- **Continue conversation** [doorluisteren] — the satellite keeps listening after a reply, without a new wake word. Decided by HA core from the chat log (reply ends in a question mark); the integration has no switch for it.
- **Repair issue** — a user-facing HA notification under *Settings → Repairs* with an optional fix flow. Here: *model retired*, with a button that switches to a suggested model (MA-14).
- **Diagnostics** — the JSON file a user downloads from the integration's ⋮ menu to attach to a bug report; the API key is redacted (MA-14).
- **Reconfigure** — HA's flow for changing a config entry's data (here: the API key) without removing it (MA-14).
- **Spoken error** [gesproken foutmelding] — a short, translated sentence the conversation agent returns instead of raising when Mistral fails, so the satellite says what went wrong. In the pipeline language; English when there is no translation.
- **Reauth** — HA's flow for re-entering the API key. Started automatically when Mistral answers 401.

## Mistral side

- **Model** — a Mistral chat model ID, preferably a `-latest` alias (e.g. `ministral-8b-latest`). *Agent-capable models* can use the Agents/Conversations API.
- **Account models** — the models Mistral lists for the user's API key and region (`GET /v1/models`). The model dropdowns in the options show them (each model once, ours first, deprecated and realtime-only models left out); the built-in lists in `const.py` are the fallback and give the labels.
- **Chat Completions API** — `/v1/chat/completions`; the default path for every conversation turn.
- **Conversations API** — `/v1/conversations`; where Mistral's built-in `web_search` tool is reachable. The integration creates no Mistral *agent* in the user's account.
- **Web-search conversation** — a Mistral-side conversation used to answer a search. On the *direct route* (trigger phrase or legacy `always`) one is kept briefly per HA conversation so follow-ups have context, then expires and is deleted. On the *model route* (the model asks for a search) each search uses a fresh, unstored one.
- **Direct route / model route** — the two ways a web search happens: *direct* sends the utterance straight to Mistral and speaks its reply; *model* lets the conversation agent call a `web_search` tool and answer in its own words.
- **Voxtral (STT)** — Mistral's speech-to-text models. Chosen in the options (*Speech-to-text model*): Voxtral Mini Transcribe 3 (`voxtral-mini-transcribe-3-0`, default), Voxtral Small Transcribe 3 (`voxtral-small-transcribe-3-0`) or their 3.1 versions (`voxtral-mini-transcribe-3-1`, `voxtral-small-transcribe-3-1`). *Batch* = upload a whole WAV; *realtime* = WebSocket streaming (MA-24).
- **Voxtral (TTS)** — Mistral's speech generation models. Chosen in the options (*Text-to-speech model*): Voxtral Mini TTS 3 (`voxtral-mini-tts-3-0`, default) or Voxtral Mini TTS 3.1 (`voxtral-mini-tts-3-1`).
- **Context bias** — up to 100 words/phrases sent to Voxtral to improve recognition of names (MA-18).
- **Voice** [stem] — a Mistral TTS voice. Has an `id` (used for synthesis) and a `name` (shown in pickers). Presets can also have a `slug`, such as `voice_3145` or `en_paul_neutral`. Voices are fetched from `/v2/audio/voices` with cursor pagination. *Custom voice* = created by the user in Mistral Studio or by cloning.
- **Account voices** — the presets and custom voices Mistral returns for the user's API key. They are the only voices shown in the voice picker of Settings → Voice assistants; the picker is empty until they have been fetched once. Labels come from the preset slug (`Paul – Angry (English)`) or its name and language (`Lotte (Dutch)`). Language matches come first, with custom voices before presets within each group; other voices remain available and the `voice_id` is never changed.
- **Refresh voices** — the button on the Mistral AI TTS device that re-fetches the account voices, so a voice made in Mistral Studio appears without a restart. A failed refresh keeps the last good list.
- **Supported language vs voice accent** — the integration preserves its existing nine TTS language choices when moving to Voxtral TTS 3 (`voxtral-mini-tts-3-0`). A *voice accent* is how a given voice sounds; choose a preset or custom voice with the desired accent.
- **Default voice** — the built-in voice used when neither the voice assistant nor a `tts.speak` call names one. Not user-configurable; the voice is chosen in the assistant settings.
- **Free tier / Experiment tier** — rate-limited Mistral API keys; Medium and Large are throttled first.

## Integration internals

- **Batch TTS** — one request, full mp3 back. Used by `tts.speak`.
- **Streaming TTS** — per-sentence WAV requests pipelined in parallel and stitched into one stream (one RIFF header, then raw PCM, with silence between sentences).
- **Sentence splitter** [zinssplitser] — `pop_complete_sentences()` in `_streaming.py`; decides when a sentence is complete enough to send to TTS.
- **Web search mode** — `model` (the model decides via a synthetic `web_search` tool), `always` (legacy), or *trigger phrases*.
- **Story** — a backlog item `MA-xx`, tracked as a GitHub issue with label `backlog`. See `docs/backlog.md`.
