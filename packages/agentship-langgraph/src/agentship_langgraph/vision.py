"""Vision: image input for the LangGraph engine.

Two pieces live here:

* :func:`assert_vision_model` — the model gate. Image input against a text-only model is a
  configuration error, and it must fail loudly naming the model rather than dropping the image
  on the floor and letting the model hallucinate an answer about a picture it never saw.
* :class:`AssetResolvingChatModel` — the ref-to-bytes boundary. History carries image blocks
  as compact ``asset://`` references; this wrapper re-materializes the bytes (as a data URL)
  fresh on every model call, so checkpoints stay small, signed-URL expiry is never a replay
  hazard, and the bytes exist only for the lifetime of one provider call.
"""

from __future__ import annotations

import base64
import logging
from typing import Any

from agentship.errors import CapabilityError
from agentship.media.assets import ASSET_SCHEME, get_asset_sink
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

logger = logging.getLogger("agentship.engine")

#: Model-id fragments known to accept image input (matched case-insensitively against the
#: LiteLLM model id). Conservative on purpose: a match means the provider documents vision;
#: anything else fails the gate with an actionable message rather than guessing.
_VISION_MARKERS = (
    "gpt-4o",
    "gpt-4.1",
    "gpt-5",
    "o3",
    "o4-mini",
    "claude-3",
    "claude-sonnet-4",
    "claude-opus-4",
    "claude-haiku-4",
    "gemini-1.5",
    "gemini-2",
    "gemini-pro-vision",
    "pixtral",
    "llava",
    "vision",
    "qwen2-vl",
    "qwen2.5-vl",
    "llama-3.2-11b",
    "llama-3.2-90b",
    "gpt-image",
)

#: Fragments that look vision-ish by the generic markers above but are not chat-vision models
#: (image GENERATION models). Checked first so ``gpt-image-1`` is not admitted as a chat model.
_NON_VISION_MARKERS = ("gpt-image", "dall-e", "stable-diffusion", "flux")


def model_supports_vision(model: str) -> bool:
    """Whether ``model`` (a LiteLLM id) is known to accept image input."""
    low = model.lower()
    if any(marker in low for marker in _NON_VISION_MARKERS):
        return False
    return any(marker in low for marker in _VISION_MARKERS)


def assert_vision_model(model: str) -> None:
    """Fail fast unless ``model`` is known to accept images, naming the model in the error."""
    if not model_supports_vision(model):
        raise CapabilityError(
            f"model {model!r} is not known to accept image input — the turn carries an "
            f"image, and dropping it would mean the model answers about a picture it never "
            f"saw. Use a vision-capable model (e.g. openai/gpt-4o, anthropic/claude-sonnet-4, "
            f"gemini/gemini-2.0-flash) or remove the image."
        )


def _as_chunk(message: Any) -> Any:
    """A full message re-framed as a chunk — carrying EVERY field, since a dropped
    tool call is a ReAct loop that never fires its tools."""
    from langchain_core.messages import AIMessageChunk, BaseMessageChunk

    if isinstance(message, BaseMessageChunk):
        return message
    carried = {
        field: getattr(message, field)
        for field in (
            "content",
            "additional_kwargs",
            "response_metadata",
            "id",
            "name",
            "tool_calls",
            "invalid_tool_calls",
            "usage_metadata",
        )
        if getattr(message, field, None) not in (None, [], {})
    }
    return AIMessageChunk(**carried)


def _data_url(mime: str, data: bytes) -> str:
    """The provider-facing form of one image: bytes inlined as a base64 data URL.

    Data URLs rather than hosted URLs because every vision provider accepts them, they need
    no public reachability, and they expire exactly when the call ends — there is no signed-URL
    lifetime to manage.
    """
    return f"data:{mime};base64,{base64.b64encode(data).decode()}"


def _asset_blocks(message: BaseMessage) -> bool:
    """Whether a message carries any ``asset://`` image block (cheap pre-scan)."""
    content = message.content
    return isinstance(content, list) and any(
        isinstance(block, dict)
        and block.get("type") == "image_url"
        and str((block.get("image_url") or {}).get("url", "")).startswith(ASSET_SCHEME)
        for block in content
    )


def _rewrite_block(block: dict, ref, data: bytes) -> dict:
    """The data-URL form of one asset image block."""
    return {"type": "image_url", "image_url": {"url": _data_url(ref.mime, data)}}


def _rebuild(message: BaseMessage, resolved: list) -> BaseMessage:
    """A copy of ``message`` with rewritten content — the checkpointed original never mutates."""
    return message.__class__(**{**message.model_dump(exclude={"content"}), "content": resolved})


async def _resolve_message(message: BaseMessage) -> BaseMessage:
    """Rewrite one message's ``asset://`` image blocks into data-URL blocks.

    A message with no asset references is returned unchanged (the common case — this check
    is a cheap string scan, so text-only conversations pay nothing). The rewrite produces a
    NEW message of the same class with the same id/metadata: the checkpointed original is
    never mutated, because the ref form is what history is supposed to keep.
    """
    if not _asset_blocks(message):
        return message
    sink = get_asset_sink()
    resolved: list[Any] = []
    for block in message.content:
        if isinstance(block, dict) and str(
            (block.get("image_url") or {}).get("url", "")
        ).startswith(ASSET_SCHEME):
            asset_id = str(block["image_url"]["url"])[len(ASSET_SCHEME) :]
            ref = await sink.stat(asset_id)
            if ref is None:
                raise CapabilityError(
                    f"image asset {asset_id!r} is no longer in the asset store — the upload "
                    f"may have expired or been stored by a different deployment"
                )
            resolved.append(_rewrite_block(block, ref, await sink.fetch(ref)))
        else:
            resolved.append(block)
    return _rebuild(message, resolved)


def _resolve_message_sync(message: BaseMessage) -> BaseMessage:
    """Sync form of the asset rewrite, for the default graph's sync ``call_model`` node."""
    if not _asset_blocks(message):
        return message
    sink = get_asset_sink()
    resolved: list[Any] = []
    for block in message.content:
        if isinstance(block, dict) and str(
            (block.get("image_url") or {}).get("url", "")
        ).startswith(ASSET_SCHEME):
            asset_id = str(block["image_url"]["url"])[len(ASSET_SCHEME) :]
            ref = sink.stat_sync(asset_id)
            if ref is None:
                raise CapabilityError(
                    f"image asset {asset_id!r} is no longer in the asset store — the upload "
                    f"may have expired or been stored by a different deployment"
                )
            resolved.append(_rewrite_block(block, ref, sink.fetch_sync(ref)))
        else:
            resolved.append(block)
    return _rebuild(message, resolved)


class AssetResolvingChatModel(BaseChatModel):
    """A chat-model wrapper that materializes ``asset://`` image refs at the call boundary.

    Wraps the resolved provider model at build time. Every invocation — plain, bound with
    tools, streamed — passes through here first, so history can carry compact references
    while the provider receives real bytes. The wrapper delegates everything to the inner
    model; the only behaviour it adds is the rewrite.
    """

    inner: Any

    model_config = {"arbitrary_types_allowed": True}

    def __getattr__(self, item: str):
        """Delegate unknown attributes (``model_kwargs``, ``temperature``, …) to the inner model.

        The wrapper is plumbing: anything a caller inspects that is not part of the rewriting
        contract belongs to the real model, and hiding it behind the wrapper reads as a lost
        configuration knob.
        """
        inner = self.__dict__.get("inner") or getattr(self, "inner", None)
        if inner is not None and item != "inner":
            return getattr(inner, item)
        raise AttributeError(item)

    @property
    def _llm_type(self) -> str:
        """Report the inner model's type so tracing/serialization attribute correctly."""
        return getattr(self.inner, "_llm_type", "asset-resolving-chat-model")

    @property
    def _identifying_params(self) -> dict:
        """The inner model's parameterization — the wrapper adds no knobs of its own."""
        return getattr(self.inner, "_identifying_params", {})

    def _dict_for_compat(self) -> dict:
        """The inner model's invocation dict, so cost/pricing see the real model id."""
        inner = self.inner
        if hasattr(inner, "_dict_for_compat"):
            return inner._dict_for_compat()
        return dict(getattr(inner, "_identifying_params", {}) or {})

    async def _resolve(self, messages: list[BaseMessage]) -> list[BaseMessage]:
        return [await _resolve_message(m) for m in messages]

    def _unwrapped_inner(self, kwargs: dict) -> tuple[Any, dict]:
        """The innermost real model plus the accumulated kwargs of every binding layer.

        ``bind_tools`` wraps the provider model in runnable bindings; their kwargs must
        travel into the model call even though the binding layer is skipped.
        """
        from langchain_core.runnables.base import RunnableBindingBase

        target = self.inner
        bound_kwargs: dict = {}
        while isinstance(target, RunnableBindingBase):
            bound_kwargs = {**target.kwargs, **bound_kwargs}
            target = target.bound
        return target, {**bound_kwargs, **kwargs}

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        resolved = [_resolve_message_sync(m) for m in messages]
        target, call_kwargs = self._unwrapped_inner(kwargs)
        # Private generate, not public invoke: the public path starts a nested model
        # run, and every consumer of the run tree then sees this turn twice.
        if hasattr(target, "_generate") and type(target)._generate is not BaseChatModel._generate:
            return target._generate(resolved, stop=stop, run_manager=None, **call_kwargs)
        reply = target.invoke(resolved, stop=stop, config={"callbacks": []}, **call_kwargs)
        return ChatResult(generations=[ChatGeneration(message=reply)])

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        resolved = await self._resolve(messages)
        target, call_kwargs = self._unwrapped_inner(kwargs)
        if hasattr(target, "_agenerate"):
            return await target._agenerate(resolved, stop=stop, run_manager=None, **call_kwargs)
        reply = await target.ainvoke(resolved, stop=stop, config={"callbacks": []}, **call_kwargs)
        return ChatResult(generations=[ChatGeneration(message=reply)])

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        from langchain_core.outputs import ChatGenerationChunk

        resolved = [_resolve_message_sync(m) for m in messages]
        target, call_kwargs = self._unwrapped_inner(kwargs)
        implemented = isinstance(target, BaseChatModel) and (
            type(target)._stream is not BaseChatModel._stream
        )
        disabled = (
            target._streaming_disabled(**{**call_kwargs, "stream": True})
            if hasattr(target, "_streaming_disabled")
            else not implemented
        )
        if implemented and not disabled:
            yield from target._stream(resolved, stop=stop, run_manager=None, **call_kwargs)
            return
        result = target._generate(resolved, stop=stop, run_manager=None, **call_kwargs)
        for generation in result.generations:
            yield ChatGenerationChunk(message=_as_chunk(generation.message))

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        from langchain_core.outputs import ChatGenerationChunk

        resolved = await self._resolve(messages)
        target, call_kwargs = self._unwrapped_inner(kwargs)

        # "Implemented" is the override check, not ``_should_stream``: that method also
        # requires a streaming callback handler or an explicit opt-in, neither of which
        # exists on a private call — yet streaming is exactly what this path is for.
        implemented = isinstance(target, BaseChatModel) and (
            type(target)._astream is not BaseChatModel._astream
            or type(target)._stream is not BaseChatModel._stream
        )
        disabled = (
            target._streaming_disabled(**{**call_kwargs, "stream": True})
            if hasattr(target, "_streaming_disabled")
            else not implemented
        )
        if implemented and not disabled:
            # The public ``astream`` would start a nested model run, and LangGraph then
            # emits every token twice — once per run. The private stream keeps the
            # provider call inside THIS run, so each token exists exactly once.
            async for chunk in target._astream(
                resolved, stop=stop, run_manager=None, **call_kwargs
            ):
                if isinstance(chunk, ChatGenerationChunk):
                    yield chunk
                else:
                    yield ChatGenerationChunk(message=chunk)
            return

        # No stream implementation on the inner model: mirror the public fallback —
        # one private generate, replayed as a single chunk.
        result = await target._agenerate(resolved, stop=stop, run_manager=None, **call_kwargs)
        for generation in result.generations:
            yield ChatGenerationChunk(message=_as_chunk(generation.message))

    def bind_tools(self, tools, **kwargs):
        """Bind tools on the INNER model, then re-wrap, so tool-schema handling is unchanged."""
        bound = (
            self.inner.bind_tools(tools, **kwargs)
            if hasattr(self.inner, "bind_tools")
            else self.inner
        )
        return AssetResolvingChatModel(inner=bound)


def wrap_for_vision(model: Any) -> Any:
    """Wrap ``model`` in the asset-resolving boundary when it is a real chat model.

    Test doubles that are not :class:`BaseChatModel` instances pass through unwrapped —
    they never hit a provider, so there is nothing to materialize for. (Their tests assert
    on the ref form directly.)
    """
    if isinstance(model, BaseChatModel):
        return AssetResolvingChatModel(inner=model)
    return model
