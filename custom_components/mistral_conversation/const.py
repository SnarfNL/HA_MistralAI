"""Constants for the Mistral AI Conversation integration."""

DOMAIN = "mistral_conversation"

# ---------------------------------------------------------------------------
# Config keys
# ---------------------------------------------------------------------------
CONF_MODEL = "model"
CONF_STT_MODEL = "stt_model"
CONF_TTS_MODEL = "tts_model"
CONF_PROMPT = "prompt"
CONF_MAX_TOKENS = "max_tokens"
CONF_TEMPERATURE = "temperature"
CONF_REASONING_EFFORT = "reasoning_effort"
CONF_WEB_SEARCH = "web_search"
CONF_WEB_SEARCH_MODE = "web_search_mode"
CONF_WEB_SEARCH_TRIGGER = "web_search_trigger"
CONF_TTS_MODE = "tts_mode"
# Lives in entry.data (next to the API key), not in the options: it decides which
# host validates the key.
CONF_API_REGION = "api_region"

CONF_TTS_GAIN_DB = "tts_gain_db"
# Note: device control uses HA's native CONF_LLM_HASS_API from homeassistant.const

# tts_mode values
TTS_MODE_STREAM = "stream"
TTS_MODE_BATCH = "batch"
TTS_MODES = [TTS_MODE_STREAM, TTS_MODE_BATCH]

# web_search_mode values
#   model  — the model decides per turn by calling a `web_search` tool. Keeps
#            HA tools available, so one turn can both search and control devices.
#   always — legacy behaviour: every turn goes to the Conversations API (no HA tools).
WEB_SEARCH_MODE_MODEL = "model"
WEB_SEARCH_MODE_ALWAYS = "always"
WEB_SEARCH_MODES = [WEB_SEARCH_MODE_MODEL, WEB_SEARCH_MODE_ALWAYS]

# Name of the synthetic function tool the model calls to request a web search.
# Mistral's built-in {"type": "web_search"} tool is NOT accepted by
# /v1/chat/completions (HTTP 400 "WebSearchTool connector is not supported",
# code 1800) even though the API reference lists it in the `tools` union — it is
# only honoured on /v1/agents and /v1/conversations. So we expose web search as
# an ordinary function tool and service the call ourselves via the Conversations API.
WEB_SEARCH_TOOL_NAME = "web_search"

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
DEFAULT_MODEL = "ministral-8b-latest"
DEFAULT_MAX_TOKENS = 1024
DEFAULT_TEMPERATURE = 0.7  # Mistral range: 0.0–1.0
# Not a Mistral value: nothing is sent, so the model uses its own default.
REASONING_EFFORT_DEFAULT = "default"
DEFAULT_WEB_SEARCH = False
DEFAULT_WEB_SEARCH_MODE = WEB_SEARCH_MODE_MODEL
# Optional comma-separated trigger phrases. When non-empty they are LEADING:
# an utterance starting with one of them is sent straight to the Conversations API
# (phrase stripped), and anything else skips web search entirely. Empty (the
# default) leaves routing to `web_search_mode`. Opt-in by design — trigger
# phrases are language-specific, so shipping a list would only fit some users.
DEFAULT_WEB_SEARCH_TRIGGER = ""
DEFAULT_TTS_VOICE = "en_paul_neutral"
DEFAULT_TTS_MODE = TTS_MODE_STREAM
# Volume boost for spoken replies, in dB. Mistral's /v1/audio/speech has no
# volume parameter, so the integration scales the audio itself. 0 = unchanged.
DEFAULT_TTS_GAIN_DB = 0
TTS_GAIN_DB_MAX = 12

DEFAULT_PROMPT = (
    "You are a helpful voice assistant for a smart home called {{ ha_name }}.\n"
    "Answer in the same language the user speaks.\n"
    "Be concise and friendly.\n"
    "For straightforward home control commands, briefly confirm the action "
    "taken without asking follow-up questions.\n"
    "Your responses are read aloud by text-to-speech, so reply in plain text.\n"
    "Do not use markdown formatting that cannot be read aloud, such as "
    "asterisks for bold, underscores for italics, backticks, bullet lists, emojis, "
    "or headers.\n"
    "Today is {{ now().strftime('%A, %B %d, %Y') }}."
)

# ---------------------------------------------------------------------------
# Available chat models
# Ordered by suitability for home automation (fast + instruction-following first)
#
# The options dialog offers the models of the user's account (GET /v1/models,
# see _models.py). These lists only set the order and the labels there, and
# are the fallback when that list cannot be fetched.
#
# Status verified against Mistral's model lifecycle docs, December 2026:
#   - "-latest" aliases always resolve to Mistral's current model for that
#     name, so they track new releases automatically (e.g. mistral-large-latest
#     now serves Mistral Large 3, ministral-8b-latest now serves the Ministral 3
#     generation). Only dated/pinned model IDs (e.g. mistral-medium-2505) go
#     stale — avoid pinning those in this list.
#   - "open-mistral-nemo" (Mistral Nemo 12B) is deprecated & retired per
#     Mistral's model lifecycle table and has been removed from this list.
#     Existing configs still set to it should switch to ministral-8b-latest
#     or ministral-3b-latest.
#   - "ministral-14b-latest" (Ministral 3 14B, released December 2025) is new:
#     the largest model in the Ministral 3 edge family, comparable in quality
#     to the old Mistral Small 3.2 but still cheap and fast.
#   - Free/"Experiment" tier API keys get rate-limited trial access to all
#     models per Mistral's own docs, but Mistral does not publish which
#     models get throttled or blocked first, or exactly how hard. In
#     practice the pricier models (Medium, Large) are the ones most likely
#     to hit those limits on a free-tier key — see the model dropdown in the
#     options dialog for a per-model note.
#   - "mistral-5-nano" / "mistral-5-flash" (Mistral 5, 2026-12-17, public
#     preview) added 2026-12-18 — function-calling and agents-conversations
#     per docs.mistral.ai; plain IDs track 5.x, mistral-5-0-* is the pinned alias.
#   - "mistral-medium-latest" (Mistral Medium 3.5) is deprecated since
#     October 31, 2026 and retires on April 30, 2027; Mistral recommends
#     Mistral Large 4 instead. It is no longer offered, but a setup that uses
#     it keeps it (with web search) until Mistral retires it.
# ---------------------------------------------------------------------------
CHAT_MODELS = [
    "ministral-8b-latest",  # Best for HA: fast, great instruction following, low cost
    "ministral-3b-latest",  # Ultra-fast, lightweight, simple commands
    "ministral-14b-latest",  # New (Ministral 3, Dec 2025): strongest small/edge model
    "mistral-5-nano",  # Mistral 5 Nano (Dec 2026): fast & cheap MoE, 1M context
    "mistral-small-latest",  # Balanced: speed + quality (Mistral Small 4)
    "mistral-5-flash",  # Mistral 5 Flash (Dec 2026): frontier reasoning, agentic
    "mistral-large-latest",  # Most capable (Mistral Large 4); pricier — often rate-limited on free-tier keys
]

# The reasoning_effort values each model accepts, lowest first. Only used when
# GET /v1/models gives no `reasoning_efforts` for the model (see _models.py).
# Mistral 5: model card; the others: docs.mistral.ai, December 2026. Mistral
# Medium is no longer offered, but existing setups can still use it.
REASONING_EFFORTS = {
    "mistral-5-nano": ["low", "high", "max"],
    "mistral-small-latest": ["none", "high"],
    "mistral-5-flash": ["low", "high", "max"],
    "mistral-large-latest": ["low", "medium", "high"],
    "mistral-medium-latest": ["none", "high"],
}

# Models that support the Agents/Conversations API (required for web search)
AGENT_CAPABLE_MODELS = [
    "mistral-small-latest",
    "mistral-medium-latest",
    "mistral-large-latest",
    "mistral-5-nano",
    "mistral-5-flash",
]


def supports_web_search(model: str, region: str | None = None) -> bool:
    """True when *model* can use web search (Agents/Conversations API).

    Web search is treated as unavailable on the regional endpoints until
    ``POST /v1/conversations`` has been verified there: Mistral's docs say
    nothing about it, and sending it to the global host instead would defeat
    the point of choosing a region.
    """
    if region not in (None, REGION_GLOBAL):
        return False
    return any(model.startswith(m) for m in AGENT_CAPABLE_MODELS)

# ---------------------------------------------------------------------------
# STT
# ---------------------------------------------------------------------------
# Explicit Voxtral 3 IDs: older aliases can still resolve to Voxtral 2.
DEFAULT_STT_MODEL = "voxtral-mini-transcribe-3-0"
# Models that take a whole recording on /v1/audio/transcriptions. The realtime
# models need a WebSocket session and are not offered here (MA-24). Voxtral 3.1
# (December 2026, Public Preview) is offered next to 3.0; the default stays on
# 3.0, so existing setups do not change.
STT_MODELS = [
    "voxtral-mini-transcribe-3-0",  # Fast and cheap; supports every offline feature
    "voxtral-small-transcribe-3-0",  # Most accurate; Public Preview, slightly pricier
    "voxtral-mini-transcribe-3-1",  # Newer Mini: 54 languages, same price
    "voxtral-small-transcribe-3-1",  # Newer Small: most accurate, 54 languages
]

# ---------------------------------------------------------------------------
# TTS
# ---------------------------------------------------------------------------
DEFAULT_TTS_MODEL = "voxtral-mini-tts-3-0"
# Models for /v1/audio/speech. Voxtral Mini TTS 3.1 (December 2026, Public
# Preview) adds languages and 7 preset voices; the default stays on 3.0.
TTS_MODELS = [
    "voxtral-mini-tts-3-0",
    "voxtral-mini-tts-3-1",
]

# Preserve the existing TTS language choices. Voices have their own accents;
# the account's presets and custom voices are fetched separately (see
# _voices.py and MistralTTSEntity.async_refresh_voices).
TTS_LANGUAGES = ["en", "fr", "es", "pt", "it", "nl", "de", "hi", "ar"]

# --- Streaming ----------------------------------------------------------
# Cap on concurrently in-flight Mistral TTS requests (one per sentence).
# Bounds memory and outbound concurrency if the LLM emits many sentences in
# a burst.
TTS_MAX_INFLIGHT_SENTENCES = 2

# Don't fire TTS for sentences shorter than this — avoids spamming the API
# on stray "OK." or single-word fragments and waiting on TTFB for nothing.
TTS_MIN_SENTENCE_CHARS = 12

# Standard PCM-WAV header size for Mistral's streaming WAV: RIFF(8) + WAVE(4)
# + fmt subchunk(24) + data subchunk header(8) = 44 bytes. Verified
# empirically against api.mistral.ai with response_format=wav, stream=true.
TTS_WAV_HEADER_SIZE = 44

# Silence (zero PCM samples) inserted between sentences in streaming mode to
# give natural pauses at sentence boundaries. Without it, the per-sentence
# requests concatenate with no audible gap because each Mistral call ends
# right at the last phoneme. Mistral's streaming WAV is 24 kHz × 16-bit ×
# mono = 48000 bytes / second, so 14400 bytes ≈ 300 ms of silence — within
# the natural 200–400 ms range of a human inter-sentence pause.
TTS_INTER_SENTENCE_SILENCE_BYTES = 14_400

# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
MISTRAL_API_BASE = "https://api.mistral.ai/v1"

# Regional inference (https://docs.mistral.ai/inference/regional-inference):
# 1.1x the list price, only models hosted in that region, and no Agents, Batch
# or Files API.
REGION_GLOBAL = "global"
REGION_EU = "eu"
REGION_US = "us"
API_REGIONS = [REGION_GLOBAL, REGION_EU, REGION_US]
DEFAULT_API_REGION = REGION_GLOBAL
REGION_BASES = {
    REGION_GLOBAL: MISTRAL_API_BASE,
    REGION_EU: "https://api.eu.mistral.ai/v1",
    REGION_US: "https://api.us.mistral.ai/v1",
}


def api_base(region: str | None) -> str:
    """Base URL for *region*; a missing or unknown region means global."""
    return REGION_BASES.get(region or DEFAULT_API_REGION, MISTRAL_API_BASE)

# Max tool-call round-trips to prevent infinite loops
MAX_TOOL_ITERATIONS = 10
