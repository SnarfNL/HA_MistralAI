<a name="readme-top"></a>

<div align="center">
  <img src="custom_components/mistral_conversation/icon@2x.png" alt="Mistral AI Conversation" width="128" height="128">

  <h1>Mistral AI Conversation</h1>
  <p><strong>Home Assistant custom integration — Mistral AI as conversation agent, Voxtral for speech-to-text, and Mistral TTS for text-to-speech.</strong></p>

  <p><em>⚠️ Please note this is not an officially supported integration and is not affiliated with Mistral AI in any way.</em></p>

  [![hacs_badge](https://img.shields.io/badge/HACS-Custom-orange.svg?style=for-the-badge)](https://github.com/hacs/integration)
  [![HA Version](https://img.shields.io/badge/Home%20Assistant-2025.10%2B-blue?style=for-the-badge&logo=home-assistant)](https://www.home-assistant.io/)
  [![Mistral AI](https://img.shields.io/badge/Mistral%20AI-Powered-orange?style=for-the-badge)](https://mistral.ai/)
  [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE)
  [![Buy Me a Coffee](https://img.shields.io/badge/Buy%20Me%20a%20Coffee-ffdd00?style=for-the-badge&logo=buy-me-a-coffee&logoColor=black)](https://buymeacoffee.com/SnarfNL)
</div>

> [!IMPORTANT]
> **Mistral's Free plan no longer includes API access (since November 2026).**
> On a Free plan, requests from this integration fail even though everything looks fine in Mistral's console.
> Typical signs:
> - The Home Assistant log shows *"Mistral is temporarily overloaded"* or *"TTS sentence 0 failed"*.
> - Mistral answers `429 Rate limit exceeded` (code `1300`), even for a single request.
> - The **Limits** page shows normal limits, and the **Studio playground** works. The playground uses your login, not your API key.
>
> **To fix this:** buy credits, turn on pay-as-you-go, and then check your key. See [Mistral account and billing](#mistral-account-and-billing) for the steps.

---

## Support

If this integration is useful to you, you can support its development with a coffee. Thank you!

<a href="https://buymeacoffee.com/SnarfNL" target="_blank"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me A Coffee" height="41" width="174"></a>

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Table of Contents

1. [About](#about)
2. [Features](#features)
3. [Requirements](#requirements)
4. [Installation](#installation)
5. [Configuration](#configuration)
   - [Creating an API key](#creating-an-api-key)
   - [Mistral account and billing](#mistral-account-and-billing)
   - [Setting up the integration](#setting-up-the-integration)
   - [Selecting as voice assistant](#selecting-as-voice-assistant)
6. [Options](#options)
   - [Available models](#available-models)
   - [System prompt](#system-prompt)
   - [Continue conversation](#continue-conversation)
   - [Web search (Beta)](#web-search-beta)
7. [Controlling devices](#controlling-devices)
8. [Using as a service action](#using-as-a-service-action)
9. [Speech recognition (STT)](#speech-recognition-stt)
10. [Text-to-speech (TTS)](#text-to-speech-tts)
11. [FAQ](#faq)
12. [Release Notes](#release-notes)
13. [Support](#support)
14. [License](#license)

---

## About

This integration makes **Mistral AI** available as a fully-featured conversation agent inside Home Assistant's built-in Assist voice pipeline. It also registers **Voxtral** (Mistral's own speech-to-text model) as a native HA STT provider — creating two separate devices, one for conversation and one for transcription, just like the official Google Gemini integration.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Features

| Feature | Status | Description |
|---|---|---|
| Conversation agent in HA Assist | ✅ | Selectable as agent in Voice Assistants |
| Smart home control | ✅ | Control lights, switches, covers, locks, etc. |
| Speech recognition (STT) | ✅ | Voxtral Mini via `/v1/audio/transcriptions` |
| Text-to-speech (TTS) | ✅ | Mistral TTS via `/v1/audio/speech` with multiple voices |
| Streaming TTS | ✅ | Low-latency SSE WAV with sentence-level pipelining (≥ v0.4.0) |
| Conversation memory | ✅ | Context kept per session until 5 min idle (HA timeout). |
| Jinja2 system prompt | ✅ | Templates with `{{ now() }}`, `{{ ha_name }}` etc. |
| Multilingual | ✅ | Responds in the user's language |
| Continue conversation | ✅ | Home Assistant keeps the microphone open after a reply that ends in a question |
| Web search | ✅ | Model-decided web search via the Conversations API, or trigger phrases (Beta) |
| Separate devices | ✅ | Conversation and STT appear as separate HA devices |

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Requirements

| Requirement | Minimum version |
|---|---|
| Home Assistant Core | 2025.10 |
| Python | 3.13 |
| Mistral AI account with pay-as-you-go and credits + API key | — (see [Mistral account and billing](#mistral-account-and-billing)) |

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Installation

### Via HACS (recommended)

1. HACS → **Integrations** → ⋮ → **Custom repositories**
2. URL: `https://github.com/SnarfNL/HA_MistralAI` — category: **Integration**
3. Search "Mistral AI Conversation" → **Download**
4. **Fully restart** Home Assistant

### Manual

1. Copy `custom_components/mistral_conversation/` to `/config/custom_components/`
2. Remove old `__pycache__` directories if updating from a previous version:
   ```bash
   rm -rf /config/custom_components/mistral_conversation/__pycache__
   ```
3. **Fully restart** Home Assistant (not just reload)

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Configuration

### Creating an API key

1. Sign up at [mistral.ai](https://mistral.ai/)
2. Set up billing first, as described in [Mistral account and billing](#mistral-account-and-billing). A key on the Free plan cannot call the API.
3. Go to [console.mistral.ai/api-keys](https://console.mistral.ai/api-keys)
4. Click **Create new key** and copy it immediately. Never paste it in an issue, a chat or a log.

### Mistral account and billing

Since November 2026, Mistral's Free plan covers only Vibe and the Studio playground. It no longer includes API access.
To use the API, your organization needs **pay-as-you-go turned on and a positive credit balance**. A payment method alone is not enough.
See Mistral's [plans and limits](https://docs.mistral.ai/admin/user-management-finops/tier) and [subscriptions](https://docs.mistral.ai/admin/user-management-finops/subscriptions).

**How it shows up.** These signs mean API access is not active:

| Where | What you see |
|---|---|
| Home Assistant log | `TTS sentence 0 failed: Mistral is temporarily overloaded`, `Mistral TTS returned no audio for any sentence`, or a conversation that answers *"Mistral is temporarily overloaded"* |
| Mistral API response | `{"message":"Rate limit exceeded","type":"rate_limited","code":"1300","raw_status_code":429}`, on every request, including a single one |
| Admin Console → **Limits** | Normal limits (for example 1 request/s and 3,600 audio seconds/min). This page does **not** show that API access is off. |
| Studio playground | Works, because it uses your login and not your API key |

The integration accepts such a key during setup, because Mistral's model list (`GET /v1/models`) still answers for it.

**Steps to turn API access on:**

1. In the [Admin Console](https://admin.mistral.ai/), open **Billing → Credits → Add credits** and buy a small amount. Pay-as-you-go is prepaid, so credits must be there before you can turn it on.
2. Open **Subscription** and turn **pay-as-you-go** on. It is off by default.
3. Under **Billing**, set a **monthly spending limit**.
4. Wait a few minutes.
5. Test the key outside Home Assistant (see the commands below). If it still returns 429, create a new key and test again.
6. In Home Assistant, open **Settings → Devices & Services → Mistral AI Conversation → ⋮ → Reconfigure**, and enter the key there.

Costs for voice use are low. Voxtral TTS 3 costs $13 per million characters, so a spoken reply of 100 characters costs about $0.0013.

**Test the key.** Replace `YOUR_API_KEY` and `YOUR_VOICE_ID`, for example `en_paul_neutral`.

PowerShell (paste as one block):

```powershell
$key = "YOUR_API_KEY"; $voice = "YOUR_VOICE_ID"
$body = @{ model = "voxtral-mini-tts-3-0"; input = "Hello"; voice_id = $voice; response_format = "mp3" } | ConvertTo-Json
try { $r = Invoke-WebRequest -UseBasicParsing -Uri "https://api.mistral.ai/v1/audio/speech" -Method Post -Headers @{ Authorization = "Bearer $key" } -ContentType "application/json" -Body $body; Write-Host "OK ($($r.RawContentLength) bytes)" -ForegroundColor Green } catch { Write-Host "HTTP $([int]$_.Exception.Response.StatusCode)" -ForegroundColor Red; Write-Host $_.ErrorDetails.Message }
```

Linux / macOS:

```bash
curl -s -o /dev/null -w "HTTP %{http_code}\n" https://api.mistral.ai/v1/audio/speech \
  -H "Authorization: Bearer YOUR_API_KEY" -H "Content-Type: application/json" \
  -d '{"model":"voxtral-mini-tts-3-0","input":"Hello","voice_id":"YOUR_VOICE_ID","response_format":"mp3"}'
```

`HTTP 200` / `OK` means the key works. A `429` with code `1300` means API access is still off.
If you use a regional endpoint, replace `api.mistral.ai` with `api.eu.mistral.ai` or `api.us.mistral.ai`.

### Setting up the integration

1. **Settings → Devices & Services → + Add Integration**
2. Search for **Mistral AI Conversation**
3. Enter your API key → **Submit**

**Region (optional):** next to the API key you can choose where Mistral processes your
requests: *Global* (`api.mistral.ai`, the default), *EU* (`api.eu.mistral.ai`) or *US*
(`api.us.mistral.ai`). The EU and US options use Mistral's
[regional inference](https://docs.mistral.ai/inference/regional-inference): it costs 1.1×
the normal price, only offers models hosted in that region (the list can differ), and
**web search is not available** on it. Change it later with **Reconfigure** (⋮ menu of
the integration).

### Selecting as voice assistant

1. **Settings → Voice Assistants** → click your assistant
2. Set **Conversation agent** to **Mistral AI Conversation**
3. Optionally set **Speech-to-text** to **Mistral AI STT (Voxtral)**
4. Save

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Options

Click the integration → **Configure** to change settings.

| Option | Default | Description |
|---|---|---|
| **AI model** | `ministral-8b-latest` | Which Mistral model to use |
| **Speech-to-text model** | `voxtral-mini-transcribe-3-0` | Which Voxtral model transcribes speech — see [Choosing the STT model](#choosing-the-stt-model) |
| **Text-to-speech model** | `voxtral-mini-tts-3-0` | Which Voxtral model speaks the replies — see [Voxtral TTS specifications](#voxtral-tts-specifications) |
| **System prompt** | See below | Jinja2 template with AI instructions |
| **Temperature** | `0.7` | Creativity: 0.0 = deterministic, 1.0 = creative |
| **Max tokens** | `1024` | Maximum response length |
| **Reasoning effort** | `Mistral's default` | How long the model thinks before it answers — see [Reasoning effort](#reasoning-effort) |
| **Control HA** | On | Allow the AI to control exposed devices |
| **Web search** | Off | Allow the AI to search the web (Beta) |
| **Web search routing** | `Let the model decide` | How web search is triggered — see below |
| **Web search trigger phrases** | *(empty)* | Optional phrases that force a web search — see below |
| **TTS mode** | `Streaming` | `Streaming` (SSE WAV with sentence-level pipelining) or `Batch` (single MP3 request) |
### Available models

The model dropdowns in the options are filled from **your Mistral account**: when the options open, the integration asks Mistral which models your API key (and region) can use (`GET /v1/models`, free of charge). A model Mistral releases shows up there without an integration update. The list shows chat models that can call tools (needed to control Home Assistant), each model once; deprecated models and realtime-only speech models are left out. The models below come first and have a description; other models are shown by their Mistral ID. If Mistral cannot be reached, the last list is used, or else the built-in list below.

Verified against Mistral's model lineup, December 2026. Most entries use Mistral's `-latest` aliases, which track the current model automatically as Mistral ships new versions (e.g. `mistral-large-latest` now serves Mistral Large 4).

| Model | Speed | Cost | Best for |
|---|---|---|---|
| `ministral-8b-latest` ⭐ | ★★★★★ | $ | Home automation commands — fast, accurate, cheap |
| `ministral-3b-latest` | ★★★★★ | $ | Ultra-simple commands, lowest latency |
| `ministral-14b-latest` 🆕 | ★★★★ | $ | New (Dec 2025). Strongest of the small edge models |
| `mistral-5-nano` 🆕 | ★★★★★ | $ | New (Dec 2026). Mistral 5 Nano — 95B/6.7B-active MoE, fast and cheap, 1M context |
| `mistral-small-latest` | ★★★★ | $$ | Balanced: quality and speed |
| `mistral-5-flash` 🆕 | ★★★★ | $$ | New (Dec 2026). Mistral 5 Flash — 422B/24B-active MoE, frontier reasoning, agentic |
| `mistral-large-latest` | ★★★ | $$$$ | Complex reasoning, long conversations (Mistral Large 4); heavier and pricier |

> **Recommendation:** Start with `ministral-8b-latest`. It has excellent instruction-following, handles structured JSON output reliably (needed for device control), and costs a fraction of larger models.
>
> **Deprecated:** `mistral-medium-latest` (Mistral Medium 3.5) is deprecated by Mistral since 31 October 2026 and is retired on 30 April 2027; Mistral recommends Mistral Large 4 instead. It is no longer offered for new choices, but a setup that uses it keeps it (with web search) until then. When Mistral retires it, a repair notification offers a switch.
>
> **Removed:** `open-mistral-nemo` (Mistral Nemo 12B) has been deprecated and retired by Mistral and no longer works — switch to `ministral-8b-latest` or `ministral-3b-latest` if your config still uses it.

### Reasoning effort

Some models think before they answer. This setting tells them how much: a lower effort can give faster replies, a higher one can give more thorough answers and use more tokens. It is only shown for a model that accepts it, and the choices depend on the model:

| Model | Choices | Mistral's default |
|---|---|---|
| `mistral-5-nano`, `mistral-5-flash` | Low, High, Maximum | High |
| `mistral-large-latest` | Low, Medium, High | High |
| `mistral-small-latest`, `mistral-medium-latest` | None, High | not documented |

For other models, the choices come from your Mistral account. The setting applies to the conversation agent and to AI Task, not to the web search itself. If you switch to a model that does not accept your choice, it goes back to *Mistral's default*.

> **Tip:** for voice control with Mistral 5 Nano, choose **Low** and set the temperature to `1`. Mistral recommends both: low effort when speed matters, and temperature 1 for this model. For short questions the difference in speed can be too small to notice.

### System prompt

The system prompt supports Jinja2 templates:

```jinja2
You are a helpful voice assistant for {{ ha_name }}.
Answer in the same language the user speaks.
Today is {{ now().strftime('%A, %B %d, %Y') }} and the time is {{ now().strftime('%H:%M') }}.
Be concise and friendly.
For straightforward home control commands, briefly confirm the action taken without asking follow-up questions.
Your responses are read aloud by text-to-speech, so reply in plain text.
Do not use markdown formatting that cannot be read aloud, such as asterisks for bold, underscores for italics, backticks, bullet lists, emojis, or headers.
```

**Available template variables:**

| Variable | Description |
|---|---|
| `{{ ha_name }}` | Your Home Assistant location name |
| `{{ now() }}` | Current datetime object |
| `{{ now().strftime(…) }}` | Formatted date/time string |

### Continue conversation

There is no option for this: Home Assistant core decides. When a reply ends in a question mark (`?`, `？` or `;`), core sets the `continue_conversation` flag on the result and the satellite keeps listening without a new wake word. A question mark in the middle of a reply does not count.

> **Note:** Replies that come from the web-search path (`always` mode and trigger phrases) do not go through the chat log yet, so they never continue the conversation. This is tracked in MA-02.

> **Note:** This feature requires a satellite device that supports `assist_satellite.start_conversation`. Behaviour may vary between satellite types.

### Web search (Beta)

Web search is only available through Mistral's **Conversations API**, which is a separate,
slower endpoint than the regular chat completions call and **cannot carry Home
Assistant tools**. A turn answered by the Conversations API therefore cannot control
your devices. Requires a model that supports Mistral's built-in web search (`mistral-5-nano`, `mistral-5-flash`,
`mistral-small-latest` or `mistral-large-latest`; `mistral-medium-latest` until Mistral retires it).

**Web search routing** controls when that endpoint is used:

| Mode | Behaviour |
|---|---|
| **Let the model decide** (default) | Web search is offered to the model as a tool. It searches only when it judges a search is needed, and Home Assistant tools stay available — so one turn can search *and* control devices. |
| **Always search** | Legacy behaviour: every request goes to the Conversations API. Slower, and device control does not work on those turns. |

> **Performance note:** enabling web search with **Always search** routes *every*
> utterance — including "turn on the lamp" — through the Conversations API. Use
> **Let the model decide**, or set trigger phrases, to keep ordinary commands on
> the fast path.

**Web search trigger phrases** (optional) is a comma-separated list, for example:

```
search for, look up, google
```

When it is non-empty it **takes precedence over the routing mode**: only utterances
that *start with* one of the phrases search the web (the phrase itself is stripped
from the query), and every other utterance never searches. If several phrases
match, the longest one wins. Matching is case-insensitive. Leave the field empty
to let the routing mode decide.

Trigger phrases are language-specific, so nothing is shipped by default. Dutch
users might use `zoek op, zoek online, google`; German users `suche, google`.

> Note: with trigger phrases set, a matching turn goes straight to the Conversations API
> and so cannot control devices — that is the same trade-off as **Always search**,
> just limited to utterances you opt into.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Controlling devices

Enable **Allow AI to control Home Assistant devices** in the options, then expose the entities you want via **Settings → Voice Assistants → Exposed devices**.

### Example commands

| What you say | What happens |
|---|---|
| "Turn off the kitchen light" | `light.turn_off` |
| "Open the blinds" | `cover.open_cover` |
| "Lock the front door" | `lock.lock` |
| "Play something in the living room" | `media_player.media_play` |
| "Activate the movie scene" | `scene.turn_on` |

### Supported domains

`light` · `switch` · `cover` · `media_player` · `fan` · `climate` · `lock` · `alarm_control_panel` · `scene` · `script` · `automation` · `homeassistant`

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Using as a service action

Use `conversation.process` in automations or scripts:

```yaml
action: conversation.process
data:
  agent_id: conversation.mistral_ai_conversation
  text: "What is the temperature in the living room?"
response_variable: result
```

The response text is in `result.response.speech.plain.speech`.

### Example: Smart doorbell notification

```yaml
alias: Smart doorbell notification
sequence:
  - action: conversation.process
    data:
      agent_id: conversation.mistral_ai_conversation
      text: >
        The doorbell rang at {{ now().strftime('%H:%M') }}.
        Write a short, friendly notification message.
    response_variable: ai_result
  - action: notify.mobile_app
    data:
      title: "Doorbell 🔔"
      message: "{{ ai_result.response.speech.plain.speech }}"
```

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Speech recognition (STT)

A `stt.mistral_ai_stt_voxtral` entity is registered automatically.

### Voxtral specifications

| Property | Value |
|---|---|
| Model | Voxtral Mini Transcribe 3 (`voxtral-mini-transcribe-3-0`, default), Voxtral Small Transcribe 3 (`voxtral-small-transcribe-3-0`), or their 3.1 versions (`voxtral-mini-transcribe-3-1`, `voxtral-small-transcribe-3-1`) |
| Supported format | WAV (16-bit, 16 kHz, mono PCM) |
| Languages offered in HA | Arabic, Chinese, Dutch, English, French, German, Hindi, Italian, Japanese, Korean, Portuguese, Russian, Spanish (auto-detect when none is chosen) |
| Pricing | See [Mistral's current pricing](https://docs.mistral.ai/inference/pricing) |

### Choosing the STT model

Choose the model under **Settings → Devices & Services → Mistral AI Conversation → Configure → Speech-to-text model** (first step, next to the AI model):

| Model | Best for |
|---|---|
| Voxtral Mini Transcribe 3 ⭐ (`voxtral-mini-transcribe-3-0`) | Default. Fast and cheap; works well for most voice commands |
| Voxtral Small Transcribe 3 (`voxtral-small-transcribe-3-0`) | Most accurate, slightly pricier. A preview model at Mistral; try it when names or words are often misheard |
| Voxtral Mini Transcribe 3.1 🆕 (`voxtral-mini-transcribe-3-1`) | New (Dec 2026, preview). Newer Mini: 54 languages, same price |
| Voxtral Small Transcribe 3.1 🆕 (`voxtral-small-transcribe-3-1`) | New (Dec 2026, preview). Newer Small: the most accurate, 54 languages |

Like the AI model list, this list comes from your Mistral account. The realtime
models (`voxtral-mini-transcribe-realtime-…`) need a WebSocket session and are not
offered.

The **Mistral AI STT** device shows the model in use. If speech recognition fails
after switching, check the log (it names the model) and switch back to Mini.

### Setting STT language

Choose the language in **Settings → Voice assistants** (Speech-to-text language) for best accuracy. If none is chosen, Voxtral detects the language automatically.

The existing language choices are preserved. Voxtral 3 supports more languages;
see [Mistral's language documentation](https://docs.mistral.ai/studio/audio/specs-and-limits/languages).
STT uploads the completed recording as a WAV file to `/v1/audio/transcriptions`;
it does not open a realtime WebSocket session.

<p align="right">(<a href="#readme-top">back to top</a>)</p>


---

## Text-to-speech (TTS)

When the integration is installed, a **Mistral AI TTS** entity is registered automatically as a separate HA TTS provider. It uses Mistral's `/v1/audio/speech` endpoint and supports two operating modes (see [TTS modes](#tts-modes) below): low-latency streaming WAV (default, since v0.4.0) and single-shot MP3.

### TTS modes

Selectable via **Settings → Devices & Services → Mistral AI Conversation → Configure → Text-to-speech mode**:

| Mode | Behaviour | First audio | Best for |
|---|---|---|---|
| **Streaming** *(default)* | Server-Sent Events with chunked WAV. Sentences are extracted from the LLM token stream and dispatched to Mistral in parallel (up to 2 concurrent), with audio reassembled in strict order. | Depends on the model and network | HA Voice satellites (Voice PE, ESPHome) |
| **Batch** | Single non-streaming POST returns the full MP3 in a JSON body before any audio is yielded. | After full synthesis (~3–5 s for long replies) | Direct `tts.speak` service calls; environments where chunked HTTP is problematic |

> **Note:** Direct `tts.speak` service calls always use the batch path regardless of this setting (the service expects a single audio file, not a stream).

### Voxtral TTS specifications

| Property | Value |
|---|---|
| Model | Voxtral Mini TTS 3 (`voxtral-mini-tts-3-0`, default) or Voxtral Mini TTS 3.1 (`voxtral-mini-tts-3-1`, new in Dec 2026, preview: 39 languages, 43 preset voices). Chosen in the first options step (*Text-to-speech model*); the **Mistral AI TTS** device shows the model in use. If a voice stops working after switching, choose another voice or switch back. |
| Stream container | WAV (24 kHz, 16-bit, mono PCM) |
| Batch container | MP3 (base64-wrapped JSON response) |
| Languages offered in HA | Arabic, Dutch, English, French, German, Hindi, Italian, Portuguese, Spanish |
| Voices | Your account's Voxtral 3 presets, older presets (Paul, Jane, Oliver, Marie), and custom voices from Mistral Studio |

### Selecting a voice

Choose the voice in **Settings → Voice assistants** (Text-to-speech voice), or pass `voice` in a `tts.speak` call. Without a voice, `en_paul_neutral` is used. The integration options have no voice setting.

The picker lists the voices of your Mistral account, including custom voices from Mistral Studio. It fetches all pages from the current `/v2/audio/voices` API using `page_size` and `page_token`. After you create a new voice, press the **Refresh voices** button on the **Mistral AI TTS** device (Settings → Devices & services → Mistral AI → Mistral AI TTS) and it appears in the picker without restarting Home Assistant. A failed refresh keeps the previous list. If the list is empty, Home Assistant could not reach Mistral when it loaded; check the log and press the button again.

Voices matching the assistant's language come first, with custom voices before
presets within each group. All other voices remain available, including custom
voices without language metadata. Regional codes such as `nl-NL` match `nl`.
Older presets use labels such as `Paul – Neutral (English)`, while new presets
show their name and language, such as `Lotte (Dutch)`.

### Languages and accents

The integration keeps its existing nine language choices. Voices have their own accents (for example, Dutch text read by `Paul – Neutral (English)` has an English accent). For a native accent, choose a matching Voxtral 3 preset, such as Lotte for Dutch, or create a custom voice in Mistral Studio. See [Mistral's voice library](https://docs.mistral.ai/studio/audio/text-to-speech/voices).

### Upgrading to Voxtral 3

STT and both TTS modes use explicit Voxtral 3 model IDs. Your API key must have
access to the Voxtral 3 models. No additional Python
SDK is required: the integration uses Home Assistant's shared HTTP session and
the [Mistral REST API](https://docs.mistral.ai/api).

Existing voice selections and the default `en_paul_neutral` continue to work;
Mistral still accepts the older preset voices. Refresh the voice list to see the
new presets. See [Mistral's migration guide](https://docs.mistral.ai/studio/audio/migrate-from-voxtral-2).

After updating and restarting Home Assistant:

1. Use Assist to transcribe a spoken command with your usual STT language.
2. Refresh the voices, select a Voxtral 3 preset, and listen to an Assist reply
   in **Streaming** mode. Try a reply with more than one sentence.
3. Call `tts.speak` and check that the complete message plays. Also check a voice
   you selected before the upgrade.
4. Switch to **Batch** mode and check another Assist reply.

<p align=right>(<a href=#readme-top>back to top</a>)</p>
---

## FAQ

**Q: Every request fails with "Mistral is temporarily overloaded" or HTTP 429, even a single one.**
A: Your Mistral organization most likely has no API access. This is the case on the Free plan since November 2026.
Buy credits, turn on pay-as-you-go, and test the key; see [Mistral account and billing](#mistral-account-and-billing).
A playground that works in Studio and normal values on the Limits page do not prove that your API key works.

**Q: STT or TTS fails after upgrading to Voxtral 3.**
A: Check the Home Assistant log for the HTTP status and the request URL (for
speech generation it also names the voice), and confirm that your Mistral API key
has access to the chosen speech-to-text model (`voxtral-mini-transcribe-3-0` by default)
and the chosen text-to-speech model (`voxtral-mini-tts-3-0` by default). The integration does not automatically fall back to
Voxtral 2. If voice loading failed, press **Refresh voices** after resolving the
connection or account access issue.

**Q: The integration does not appear in the Voice Assistants dropdown.**
A: Make sure you performed a full restart (not just reload) and cleared any `__pycache__` directories.

**Q: I get a 400 Bad Request error.**
A: Check the HA logs for the full error body. A common cause is an invalid model name or a temperature value outside 0.0–1.0.

**Q: Can I use TTS with this integration?**
A: Now that Mistral has a TTS model, yes. Please refer to Text-to-speech (TTS) section for details.

**Q: How much does it cost?**
A: With `ministral-8b-latest` and typical home use, expect less than €1–2 per month. Voxtral STT adds ~€0.003/minute. See [mistral.ai/pricing](https://mistral.ai/pricing/).

**Q: Does continue conversation work on all satellites?**
A: It requires a satellite that supports the `assist_satellite` integration and `start_conversation`. It has been tested with ESPHome voice satellites. Behaviour on other devices may vary.

**Q: Are my conversations stored?**
A: Mistral AI processes requests via their servers. See their [privacy policy](https://mistral.ai/privacy-policy) for details.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Release Notes

See [CHANGELOG.md](CHANGELOG.md) for the full release history.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## License

Distributed under the MIT License. See `LICENSE` for more information.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

<div align="center">
  Made with ❤️ for the Home Assistant community<br>
  Inspired by the work of <a href="https://github.com/BlaXun/home_assistant_mistral_ai">BlaXun</a>
</div>
