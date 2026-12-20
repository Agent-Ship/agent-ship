"""Per-turn audio capture — the PCM buffers that become a trace's media references.

The trace contract (§4.13) is references, never bytes-on-spans. This module is the capture
half: one :class:`TurnAudioBuffer` per voice session accumulates the raw audio frames each
processor sees — input frames as the human speaks, output frames as TTS synthesises — and
packs them as WAV when a turn ends. WAV rather than a compressed codec because it needs no
encoder dependency: the bytes are playable as-is, and compression is a storage concern the
sink is free to apply.
"""

from __future__ import annotations

import io
import wave


class TurnAudioBuffer:
    """Accumulate one direction of one turn's PCM audio; pack it as WAV on demand.

    Cleared at each turn's start: what is captured belongs to a turn, not the session, both
    because a trace's unit is the turn and because an unbounded buffer would grow with the
    call's length. Frame rates can differ between input (transport, usually 16 kHz) and output
    (the TTS service's native rate) — the rate of the first frame wins, matching the pipeline's
    own assumption that one stream is one rate.
    """

    def __init__(self) -> None:
        """Start empty, before any turn."""
        self._chunks: list[bytes] = []
        self.sample_rate: int = 16000
        self.num_channels: int = 1

    def reset(self) -> None:
        """Drop everything buffered — called when a new turn begins."""
        self._chunks.clear()

    def add(
        self, pcm: bytes, *, sample_rate: int | None = None, num_channels: int | None = None
    ) -> None:
        """Append one frame's PCM bytes."""
        if not pcm:
            return
        if not self._chunks and sample_rate:
            self.sample_rate = sample_rate
        if num_channels:
            self.num_channels = num_channels
        self._chunks.append(pcm)

    @property
    def duration_ms(self) -> float:
        """Milliseconds of buffered audio at the current rate (16-bit samples assumed)."""
        frames = sum(len(c) for c in self._chunks) // 2
        return (frames / self.num_channels / self.sample_rate) * 1000 if self.sample_rate else 0.0

    def to_wav(self) -> bytes:
        """Pack the buffer as a 16-bit PCM WAV, or empty bytes when nothing was captured."""
        if not self._chunks:
            return b""
        out = io.BytesIO()
        with wave.open(out, "wb") as wav:
            wav.setnchannels(self.num_channels)
            wav.setsampwidth(2)
            wav.setframerate(self.sample_rate)
            wav.writeframes(b"".join(self._chunks))
        return out.getvalue()
