"""Voice cost estimation — what a turn's listening and speaking cost, in dollars.

LLM cost is already on the model spans via LiteLLM's price table, but the two thirds of a voice
turn that are not the LLM — recognition and synthesis — were invisible: a call costing cents in
speech looked free in the traces. The numbers here are list prices, read at the time of writing,
overridable by env because prices change and contracts discount; they are estimates for
evaluating the cost shape of a conversation, not billing truth.
"""

from __future__ import annotations

import os

#: USD per minute of recognized audio, by STT provider. Env: AGENTSHIP_STT_COST_PER_MIN_<P>.
_STT_PER_MINUTE = {
    "deepgram": 0.0077,  # Nova-3 list price, pay-as-you-go
    "openai": 0.006,
    "azure": 0.0167,
}

#: USD per million characters synthesized, by TTS provider. Env: AGENTSHIP_TTS_COST_PER_MCHAR_<P>.
_TTS_PER_MCHAR = {
    "openai": 15.0,  # tts-1 list price
    "deepgram": 13.5,  # Aura-2
    "azure": 16.0,
    "elevenlabs": 30.0,
}


def stt_cost_usd(provider: str | None, audio_ms: float | None) -> float | None:
    """Estimated recognition cost for ``audio_ms`` of speech, or ``None`` when unmeasurable."""
    if not provider or not audio_ms or audio_ms <= 0:
        return None
    key = f"AGENTSHIP_STT_COST_PER_MIN_{provider.upper()}"
    rate = float(os.getenv(key, _STT_PER_MINUTE.get(provider.lower(), 0.0)))
    return rate * (audio_ms / 60_000) if rate else None


def tts_cost_usd(provider: str | None, chars: int | None) -> float | None:
    """Estimated synthesis cost for ``chars`` characters, or ``None`` when unmeasurable."""
    if not provider or not chars or chars <= 0:
        return None
    key = f"AGENTSHIP_TTS_COST_PER_MCHAR_{provider.upper()}"
    rate = float(os.getenv(key, _TTS_PER_MCHAR.get(provider.lower(), 0.0)))
    return rate * (chars / 1_000_000) if rate else None
