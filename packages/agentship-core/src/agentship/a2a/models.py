"""A2A wire models and the ``AgentRef`` handle (Phase 05 · C3, C4).

Two families live here, both transport-agnostic (no ``httpx``/FastAPI), so they belong in core:

* **Authoring models** — :class:`AgentRef` and :class:`RemoteSpec`: how an author declares a
  specialist that may be in-process *or* networked. Exactly one target is required, validated at
  construction so a bad YAML block fails fast at load (§C3).
* **A2A protocol models** — :class:`AgentCard`, :class:`Message`/:class:`TextPart`, and the
  :class:`JsonRpcRequest`/:class:`JsonRpcResponse` envelope. These mirror the A2A spec's JSON
  shapes (camelCase on the wire via field aliases) so our server and client speak the protocol
  without pulling in the ``a2a-sdk`` dependency; the models are deliberately a faithful subset of
  what we implement (``message/send``, ``message/stream``, the Agent Card).

We keep these thin models rather than adopting ``a2a-sdk``'s types directly, by design:
a2a-sdk 1.x is protobuf-first (``a2a.types`` is compiled protobuf), and its only Pydantic/JSON
representation is the legacy ``a2a.compat.v0_3`` shim — adopting either would force grpc/protobuf
lock-in and protobuf-JSON semantics into this clean Pydantic/JSON service. Instead of importing
their models we *validate against* them: ``agentship-service[a2a]``'s drift guard
(``tests/test_a2a_conformance.py``) parses every shape we emit with a2a-sdk's own schema, so we
cannot drift from the spec. That is what "integrate, don't reinvent" means here — conform to the
standard's schema, without taking a dependency that fits this service poorly.
"""

from __future__ import annotations

from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from ..errors import CapabilityError

#: The A2A protocol revision our wire models target. Pinned so a spec bump is a deliberate,
#: reviewable change rather than a silent drift (R1 in the phase risks).
A2A_PROTOCOL_VERSION = "0.3.0"


# --------------------------------------------------------------------------------------------
# Authoring models — how a specialist reference is declared (in-process or networked).
# --------------------------------------------------------------------------------------------


class A2AAuthConfig(BaseModel):
    """How to authenticate an *outbound* A2A call to a remote agent (§C6).

    ``type`` selects the credential injector the client builds: ``bearer`` reads a static token
    from ``token_env``; ``oauth2`` runs client-credentials against ``token_url``; ``mtls`` uses a
    client cert/key pair. Only the fields the chosen ``type`` needs are set; the rest stay ``None``.
    """

    type: Literal["none", "bearer", "oauth2", "mtls"] = "none"
    #: Environment variable holding the static bearer token (``bearer``).
    token_env: str | None = None
    #: OAuth2 token endpoint + client credentials env vars (``oauth2``).
    token_url: str | None = None
    client_id_env: str | None = None
    client_secret_env: str | None = None
    #: Client certificate/key file paths (``mtls``).
    cert_path: str | None = None
    key_path: str | None = None


class RemoteSpec(BaseModel):
    """Where a networked specialist lives and how to reach it (§C3).

    ``url`` is the remote agent's A2A base URL; its Agent Card is fetched from ``url + card_path``
    unless a caller passes one in. ``auth`` selects the outbound credential; ``timeout_seconds``
    bounds a synchronous consult.
    """

    url: str
    card_path: str = "/.well-known/agent-card.json"
    auth: A2AAuthConfig = Field(default_factory=A2AAuthConfig)
    timeout_seconds: int = 60


class AgentRef(BaseModel):
    """A reference to a specialist, resolved either in-process or over A2A (§C3).

    Exactly one of ``local_ref`` (a locally-registered agent name) or ``remote`` (a
    :class:`RemoteSpec`) must be set — presence of ``remote`` means networked, presence of
    ``local_ref`` means in-process. Both or neither is a load-time :class:`CapabilityError` so a
    malformed ``specialists:`` block never reaches build. One reference type, two resolutions: the
    supervisor's authoring code never branches on transport.
    """

    name: str
    local_ref: str | None = None
    remote: RemoteSpec | None = None

    def model_post_init(self, _context: Any) -> None:
        """Enforce the exactly-one-target rule at construction (fail-fast at load)."""
        has_local = self.local_ref is not None
        has_remote = self.remote is not None
        if has_local == has_remote:
            raise CapabilityError(
                f"specialist {self.name!r} must set exactly one of local_ref (in-process) or "
                f"a2a/remote (networked) — got "
                f"{'both' if has_local else 'neither'}; fix the specialists block"
            )

    def is_remote(self) -> bool:
        """Whether this specialist is reached over the network (A2A) rather than in-process."""
        return self.remote is not None


# --------------------------------------------------------------------------------------------
# A2A protocol models — the Agent Card and the JSON-RPC message envelope.
# --------------------------------------------------------------------------------------------


class _A2AModel(BaseModel):
    """Base for wire models: serialise with A2A's camelCase aliases, accept either casing in."""

    model_config = ConfigDict(populate_by_name=True)


class AgentExtension(_A2AModel):
    """One protocol extension advertised under ``capabilities.extensions`` (A2A v0.3)."""

    uri: str
    description: str | None = None
    required: bool = False


class AgentCapabilities(_A2AModel):
    """The ``capabilities`` block of an Agent Card — honest flags, generated from the engine."""

    streaming: bool = False
    push_notifications: bool = Field(default=False, alias="pushNotifications")
    state_transition_history: bool = Field(default=False, alias="stateTransitionHistory")
    extensions: list[AgentExtension] = Field(default_factory=list)


class AgentSkill(_A2AModel):
    """One advertised skill on an Agent Card (A2A ``skills[]`` entry)."""

    id: str
    name: str
    description: str
    tags: list[str] = Field(default_factory=list)


class ClientCredentialsFlow(_A2AModel):
    """The OAuth2 client-credentials flow on the card (A2A ``ClientCredentialsOAuthFlow``).

    Advertised so a service-to-service caller can obtain a token on its own.
    ``token_url`` is where a client exchanges its client id/secret for a bearer token; ``scopes``
    maps each scope name the service accepts to a human description. A2A requires both on the flow.
    """

    token_url: str = Field(alias="tokenUrl")
    scopes: dict[str, str] = Field(default_factory=dict)


class OAuthFlows(_A2AModel):
    """The set of OAuth2 flows an ``oauth2`` scheme offers (A2A ``OAuthFlows``).

    We advertise only the client-credentials flow (service-to-service, which is how agents call each
    other over A2A); the other flow slots stay unset. An empty ``OAuthFlows`` is spec-valid and is
    what we emit when the author names ``oauth2`` without declaring a token endpoint.
    """

    client_credentials: ClientCredentialsFlow | None = Field(
        default=None, alias="clientCredentials"
    )


class SecurityScheme(_A2AModel):
    """A single accepted auth scheme on the card (A2A ``securitySchemes`` value).

    We advertise exactly the schemes the service enforces (they are generated from one config so
    the card and the inbound check can never drift — §C6). Only the fields a given ``type`` needs
    are set; A2A ignores the unused ``None`` fields, and the drift guard proves each variant
    validates against ``a2a-sdk``'s discriminated ``SecurityScheme`` union.
    """

    type: str
    description: str | None = None
    # apiKey schemes must declare WHERE the key travels so a client knows how to authenticate
    # (A2A/OpenAPI APIKeySecurityScheme requires both). ``location`` serialises as ``in``.
    name: str | None = None
    location: str | None = Field(default=None, alias="in")
    # oauth2 schemes carry the flows a client can use to obtain a token; unset for apiKey/mutualTLS.
    flows: OAuthFlows | None = None


class AgentCard(_A2AModel):
    """The A2A Agent Card served at ``/.well-known/agent-card.json`` (§7, §C4).

    Generated from an :class:`~agentship.spec.AgentSpec` plus the engine's real
    :class:`~agentship.engines.base.EngineCapabilities` — never hand-written — so what the card
    claims (streaming, skills, security) is exactly what the agent does. Serialise with
    ``by_alias=True`` to emit the A2A camelCase field names.
    """

    name: str
    description: str | None = None
    url: str
    version: str = "1.0.0"
    protocol_version: str = Field(default=A2A_PROTOCOL_VERSION, alias="protocolVersion")
    capabilities: AgentCapabilities = Field(default_factory=AgentCapabilities)
    default_input_modes: list[str] = Field(
        default_factory=lambda: ["text/plain"], alias="defaultInputModes"
    )
    default_output_modes: list[str] = Field(
        default_factory=lambda: ["text/plain"], alias="defaultOutputModes"
    )
    skills: list[AgentSkill] = Field(default_factory=list)
    security_schemes: dict[str, SecurityScheme] = Field(
        default_factory=dict, alias="securitySchemes"
    )
    security: list[dict[str, list[str]]] = Field(default_factory=list)


class TextPart(_A2AModel):
    """A text ``Part`` of an A2A ``Message``."""

    kind: Literal["text"] = "text"
    text: str


class DataPart(_A2AModel):
    """A structured JSON ``Part`` of an A2A ``Message`` (used for A2UI 1.0 payloads)."""

    kind: Literal["data"] = "data"
    data: dict[str, Any]
    metadata: dict[str, Any] | None = None


class Message(_A2AModel):
    """An A2A ``Message``: a role plus an ordered list of parts (§C3 mapping)."""

    role: Literal["user", "agent"] = "user"
    parts: list[TextPart | DataPart] = Field(default_factory=list)
    # The A2A spec requires every Message to carry a stable id; generate one so our outbound
    # messages are spec-conformant (verified by the schema drift guard in test_a2a_conformance).
    message_id: str = Field(default_factory=lambda: uuid4().hex, alias="messageId")

    @classmethod
    def user(cls, text: str) -> Message:
        """Build a single-text-part ``user`` message (the common inbound/outbound shape)."""
        return cls(role="user", parts=[TextPart(text=text)])

    @classmethod
    def agent(cls, text: str) -> Message:
        """Build a single-text-part ``agent`` message (a specialist's reply)."""
        return cls(role="agent", parts=[TextPart(text=text)])

    @classmethod
    def agent_with_a2ui(cls, text: str, a2ui: list[dict[str, Any]]) -> Message:
        """Build an ``agent`` message with prose text and A2UI 1.0 ``DataPart`` envelopes."""
        from ..a2ui import A2UI_MIME_TYPE

        parts: list[TextPart | DataPart] = []
        if text or not a2ui:
            parts.append(TextPart(text=text))
        for msg in a2ui:
            parts.append(DataPart(data=msg, metadata={"mimeType": A2UI_MIME_TYPE}))
        return cls(role="agent", parts=parts)

    def text(self) -> str:
        """Concatenate every text part into one string (what an engine's ``run`` consumes)."""
        return "".join(part.text for part in self.parts if isinstance(part, TextPart))


class JsonRpcError(_A2AModel):
    """The ``error`` member of a JSON-RPC failure response."""

    code: int
    message: str
    data: Any | None = None


class JsonRpcRequest(_A2AModel):
    """A JSON-RPC 2.0 request envelope (``message/send``, ``message/stream``, ``tasks/*``)."""

    jsonrpc: Literal["2.0"] = "2.0"
    id: str | int | None = None
    method: str
    params: dict[str, Any] = Field(default_factory=dict)


class JsonRpcResponse(_A2AModel):
    """A JSON-RPC 2.0 response envelope — exactly one of ``result`` or ``error`` is set."""

    jsonrpc: Literal["2.0"] = "2.0"
    id: str | int | None = None
    result: Any | None = None
    error: JsonRpcError | None = None

    @classmethod
    def ok(cls, id: str | int | None, result: Any) -> JsonRpcResponse:
        """A success response carrying ``result``."""
        return cls(id=id, result=result)

    @classmethod
    def fail(cls, id: str | int | None, code: int, message: str) -> JsonRpcResponse:
        """A failure response carrying a JSON-RPC ``error``."""
        return cls(id=id, error=JsonRpcError(code=code, message=message))
