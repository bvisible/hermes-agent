"""Progressive tool disclosure ("tool search"): MCP/plugin tools and a curated set of
event-triggered core tools are replaced in the model-visible array by three bridge tools —
tool_search / tool_describe / tool_call. Invariants: core tools (``toolsets._HERMES_CORE_TOOLS``)
and session-gated GUI toolsets never defer unless named in ``defer``; ANY deferrable tool
activates the bridge (the listing scales with budget, not activation); the catalog is
stateless — rebuilt from the live tool-defs every assembly (a session-keyed one drifts and
silently drops tools); bridge calls route through ``model_tools.handle_function_call``."""

from __future__ import annotations

import dataclasses  # //// Neoffice — #114578 backport: dataclasses.replace below
import functools
import json
import logging
import math
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

from hermes_cli.config_defaults import DEFAULT_CONFIG
from tools.registry import tool_error
from toolsets import CLIENT_SURFACE_TOOLSETS, TOOLSET_SESSION_PLATFORMS
from tools.tool_search_catalog import (
    BRIDGE_TOOL_NAMES, CHARS_PER_TOKEN, TOOL_CALL_NAME, TOOL_DESCRIBE_NAME, TOOL_SEARCH_NAME,
    CatalogEntry, _fn, _listing_group_label, _registry_entry, _registry_toolset,
    build_catalog, build_catalog_listing_with_form, search_catalog)
from tools.tool_search_validation import (
    local_batch_error, normalize_tool_call_entries, not_deferrable_error, session_unavailable_error,
    unavailable_in_session_reason, validate_deferred_call_args)
from tools.connectors import CONNECTOR_BATCH_SENTINEL, is_connector_name
from tools.connectors.search import (
    connections_in_scope, connector_entries_by_group, connectors_unavailable, remote_schemas_for)

logger = logging.getLogger("tools.tool_search")
# Bound the work one bridge call requests. Search is capped at the gateway's
# own limit: the connector search route answers 7 use_cases per request and
# returns HTTP 502 for 8 or more (measured 2026-09-09), and one local call
# maps to one gateway request. Describe has no such remote limit.
_MAX_QUERIES_PER_CALL = 7
_MAX_DESCRIBE_NAMES_PER_CALL = 10


@dataclass(frozen=True)
class ToolSearchConfig:
    """Resolved, validated tool-search configuration for a single assembly."""
    enabled: str  # "auto" | "on" | "off" — "auto" is an alias of "on" today
    # Listing budget as % of context; does NOT gate activation, only bounds how much
    # the embedded manifest may consume before it degrades (full -> names -> bare).
    threshold_pct: float  # 0..100
    search_default_limit: int
    max_search_limit: int
    listing: str = "auto"  # "auto"/"on" = embed the manifest when it fits; "off" = bare bridge
    listing_max_tokens: int = 4000  # budget = min(this, threshold_pct% of context)
    # None = curated default; an explicit list replaces it wholesale ([] = defer no core tools).
    defer_tools: Optional[frozenset] = None
    # Tools that never defer (``tools.tool_search.eager``), e.g. a small MCP read tool used
    # daily (Notion fetch), so the model skips a tool_describe round trip.
    # //// Neoffice — backport of upstream PR #114578 (open on 2026-09-25, salvages #110714):
    # //// tools.tool_search.eager and mcp_servers.<name>.defer: false. Our pole workers spent
    # //// 2 to 2.4 tool_search/tool_describe rounds (~5-7 s) before their first business tool
    # //// on almost every task (osiris, 7 days to 2026-09-25); each pole now pins the tools it
    # //// uses most. The code is upstream's verbatim: drop this marker (and the one on
    # //// _eager_mcp_toolsets) when rebasing onto a tag that contains #114578.
    eager_tools: frozenset = frozenset()

    @property
    def effective_defer_tools(self) -> frozenset:
        return _DEFAULT_DEFERRED_TOOLS if self.defer_tools is None else self.defer_tools

    @classmethod
    def from_raw(cls, raw: Any) -> ToolSearchConfig:
        """Build from a raw dict / legacy bool / None; every field is clamped and unknown
        values fall back to safe defaults — a config typo must not break the agent."""
        if not isinstance(raw, dict):  # legacy bool / None
            raw = {"enabled": "off" if raw is False else "auto"}
        max_search_limit = _clamped_int(raw.get("max_search_limit"), 25, 1, 50)
        defer_raw = raw.get("defer")
        if defer_raw is not None and not isinstance(defer_raw, (list, tuple, set)):
            # Loud, then the curated default: a scalar here means the user tried to shrink the
            # tool surface and got nothing — never silently ignore it (#116404).
            logger.warning(
                "tools.tool_search.defer is %r, expected a YAML list of tool names "
                "(e.g. [todo_list, computer_use]; [] keeps every tool eager) - "
                "using the curated default set.", defer_raw)
            defer_raw = None
        eager_raw = raw.get("eager")  # //// #114578
        return cls(
            enabled=_tri_state(raw.get("enabled", "auto")),
            threshold_pct=max(0.0, min(100.0, _safe_float(raw.get("threshold_pct"), 5.0))),
            search_default_limit=_clamped_int(
                raw.get("search_default_limit"), 5, 1, max_search_limit),
            max_search_limit=max_search_limit,
            listing=_tri_state(raw.get("listing", "auto")),
            listing_max_tokens=_clamped_int(raw.get("listing_max_tokens"), 4000, 200, 60000),
            defer_tools=(frozenset(str(n).strip() for n in defer_raw if str(n).strip())
                         if isinstance(defer_raw, (list, tuple, set)) else None),
            eager_tools=(frozenset(str(n).strip() for n in eager_raw if str(n).strip())  # //// #114578
                         if isinstance(eager_raw, (list, tuple, set)) else frozenset()))


_TRI_STATE_ALIASES = {"true": "on", "1": "on", "yes": "on", "false": "off", "0": "off", "no": "off"}


def _tri_state(value: Any) -> str:
    """Normalize an ``auto``/``on``/``off`` setting (bool-ish aliases accepted)."""
    text = str(value).strip().lower()
    return _TRI_STATE_ALIASES.get(text, text if text in ("auto", "on", "off") else "auto")


def _clamped_int(value: Any, fallback: int, lo: int, hi: int) -> int:
    """``int(value)`` (or ``fallback`` when unparseable) clamped to ``[lo, hi]``."""
    try:
        value = int(value)
    except (TypeError, ValueError):
        value = fallback
    return max(lo, min(hi, value))


def _safe_float(value: Any, fallback: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return fallback


def _config_from_loader(loader_name: str) -> ToolSearchConfig:
    """Tool-search config via ``hermes_cli.config.<loader_name>`` (defaults on any failure)."""
    try:
        import hermes_cli.config as _cfg_mod
        raw = getattr(_cfg_mod, loader_name)() or {}  # //// #114578: mcp_servers is read too
        tools_cfg = raw.get("tools")
        tools_cfg = tools_cfg if isinstance(tools_cfg, dict) else {}
        config = ToolSearchConfig.from_raw(tools_cfg.get("tool_search"))  # //// #114578
        eager_servers = _eager_mcp_toolsets(raw.get("mcp_servers"))
        if eager_servers:
            config = dataclasses.replace(config, eager_tools=config.eager_tools | eager_servers)
        return config
    except Exception as e:
        logger.debug("Failed to load tool-search config: %s", e)
        return ToolSearchConfig.from_raw(None)


# //// Neoffice — backport of upstream PR #114578 (see ToolSearchConfig.eager_tools).
def _eager_mcp_toolsets(mcp_servers: Any) -> frozenset[str]:
    """Toolset names (``mcp-<server>``) of servers pinned inline with ``mcp_servers.<name>.defer: false``.
    Per-server granularity: a small, every-turn server stays in ``tools[]`` while a tool-heavy one keeps
    deferring. Only an explicit boolean ``False`` pins — a missing or truthy key keeps the default."""
    if not isinstance(mcp_servers, dict):
        return frozenset()
    return frozenset(f"mcp-{name}" for name, entry in mcp_servers.items()
                     if isinstance(entry, dict) and entry.get("defer") is False)


load_config = functools.partial(_config_from_loader, "load_config")
load_config_readonly = functools.partial(_config_from_loader, "load_config_readonly")  # no copy


# //// Neoffice — #114578 backport: the pinned names, read like the rest of the config.
def _eager_tool_names() -> frozenset:
    try:
        return load_config_readonly().eager_tools
    except Exception:
        return frozenset()


def _core_tool_names() -> frozenset[str]:
    """Names that never defer by default (lazy: ``toolsets`` imports ``tools.registry``)."""
    try:
        from toolsets import _HERMES_CORE_TOOLS
        return frozenset(_HERMES_CORE_TOOLS)
    except Exception:
        return frozenset()


# Session-gated GUI toolsets: off ``_HERMES_CORE_TOOLS`` so non-GUI clients never pay
# their schema; once enabled they stay direct unless the deferral list names them.
_DIRECT_SURFACE_TOOLSETS = CLIENT_SURFACE_TOOLSETS | TOOLSET_SESSION_PLATFORMS.keys()

# Event-triggered tools deferred BY DEFAULT (a catalog stub suffices). Keep the curated
# list in DEFAULT_CONFIG so config discovery and runtime behavior cannot drift. An explicit
# ``defer`` list replaces this wholesale ([] = everything eager). ``clarify`` is deliberately
# absent: A/B showed deferring it collapsed structured-clarify usage (18/18 -> 7/18) — the
# ask-the-user affordance must be ambient, a stub is not enough.
_DEFAULT_DEFERRED_TOOLS = frozenset(DEFAULT_CONFIG["tools"]["tool_search"]["defer"])


def is_deferrable_tool_name(name: str, defer_tools: Optional[frozenset] = None) -> bool:
    """True if a tool is *eligible* for deferral: named in ``defer_tools`` (curated set or
    user override), OR an MCP tool, OR neither core nor a session-gated GUI surface (i.e. a
    plugin tool). Bridge names never defer; neither does a tool pinned eager by name or by its
    whole toolset (``tools.tool_search.eager`` / ``mcp_servers.<name>.defer: false``)."""
    if name in BRIDGE_TOOL_NAMES:
        return False
    # //// Neoffice — #114578: a tool pinned eager, by name or by its toolset, never defers.
    toolset = _registry_toolset(name)  # None (unregistered/malformed) never defers
    eager = _eager_tool_names()
    if name in eager or (toolset is not None and toolset in eager):
        return False
    if defer_tools is not None and name in defer_tools:
        return True
    if name in _core_tool_names():
        return False
    # //// #114578: the toolset is read at the top, before the eager check.
    return toolset is not None and (
        toolset.startswith("mcp-") or toolset not in _DIRECT_SURFACE_TOOLSETS)


def _tool_def_names(tool_defs: Iterable[dict[str, Any]]) -> Iterable[str]:
    """Function names of a tool-defs list (``""`` for a nameless def)."""
    return (_fn(td).get("name", "") for td in tool_defs)


def session_tool_names(tool_defs: Iterable[dict[str, Any]]) -> frozenset[str]:
    """Every tool name in the session's ``tool_defs`` — what this session can actually
    reach. Public wrapper over the private name extractor so callers outside this module
    (the ``model_tools`` dispatcher) can scope error messages to the real session."""
    return frozenset(n for n in _tool_def_names(tool_defs) if n)


def classify_tools(tool_defs: list[dict[str, Any]], defer_tools: Optional[frozenset] = None,
                   ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split a tool-defs list into (visible, deferrable); bridge tools are dropped (re-added
    after classification)."""
    visible: list[dict[str, Any]] = []
    deferrable: list[dict[str, Any]] = []
    for td, name in zip(tool_defs, _tool_def_names(tool_defs)):
        if name not in BRIDGE_TOOL_NAMES:
            (deferrable if is_deferrable_tool_name(name, defer_tools) else visible).append(td)
    return visible, deferrable


def _deferrable_in(tool_defs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deferrable subset of pre-assembly ``tool_defs`` under the read-only user config."""
    return classify_tools(tool_defs, load_config_readonly().effective_defer_tools)[1]


# //// Neoffice — tool_search also names the MCP tools a pin keeps loaded. Since the backport of
# //// upstream #114578 (tools.tool_search.eager), a worker's most used tools sit in its tool list
# //// and no longer in the catalog, so a search could never name them: a sales worker searched
# //// « frappe party contact update » five times, got only a generic field setter, and concluded
# //// the tool did not exist while that exact tool was loaded (capability bench, 2026-09-26). The
# //// hits come back apart, under ``loaded``; ``matches`` and every other key are unchanged.
# //// Drop this block when upstream's search covers pinned tools.
_LOADED_NOTE = (
    "Tools under `loaded` are already in your tool list: call them directly by their name, "
    f"not through `{TOOL_CALL_NAME}`, and without `{TOOL_DESCRIBE_NAME}`.")


def _loaded_mcp_in(tool_defs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """MCP tools of pre-assembly ``tool_defs`` that are NOT deferred, i.e. pinned in the model's
    tool list by ``tools.tool_search.eager`` or ``mcp_servers.<name>.defer: false``. Core and GUI
    tools are left out: they were never in the catalog, and the model is told they are listed."""
    visible = classify_tools(tool_defs, load_config_readonly().effective_defer_tools)[0]
    return [td for td, name in zip(visible, _tool_def_names(visible))
            if is_mcp_tool_name(name) or (_registry_toolset(name) or "").startswith("mcp-")]


def _loaded_hits(corpus: List[CatalogEntry], loaded_catalog: List[CatalogEntry], query: str,
                 limit: int) -> List[str]:
    """Names of the loaded tools the search would have offered before the pin: those in the
    top ``limit`` of one search over the deferred corpus plus the loaded tools. A loaded-only
    corpus would skew the rarest-token gate, and going past the top ``limit`` would offer weak
    hits (a generic « create » tool for « create quotation »)."""
    if not loaded_catalog:
        return []
    loaded_names = {entry.name for entry in loaded_catalog}
    return [entry.name for entry in search_catalog(corpus + loaded_catalog, query, limit=limit)
            if entry.name in loaded_names]
# //// END Neoffice ////


def estimate_tokens_from_schemas(tool_defs: Iterable[dict[str, Any]]) -> int:
    """Token cost via the chars/4 rule (order-of-magnitude precision suffices)."""
    def _chars(td: dict[str, Any]) -> int:
        try:
            return len(json.dumps(td, ensure_ascii=False, separators=(",", ":")))
        except (TypeError, ValueError):
            return len(str(td))
    return math.ceil(sum(map(_chars, tool_defs)) / CHARS_PER_TOKEN)


def should_activate(config: ToolSearchConfig, deferrable_tokens: int,
                    context_length: Optional[int], *, connections_granted: bool = False) -> bool:
    """``"off"`` never activates; ``"on"``/``"auto"`` activate whenever any deferrable tool
    exists ("auto" is reserved for a future budget-gated mode — do not distinguish them
    without that design). ``context_length`` is kept for caller compatibility."""
    if config.enabled == "off":
        return False
    if deferrable_tokens > 0:
        return True
    return connections_granted


def listing_token_budget(config: ToolSearchConfig, context_length: Optional[int]) -> int:
    """``min(listing_max_tokens, threshold_pct% of context)``; unknown context uses a 10K
    percentage leg (5% of a typical 200K window)."""
    pct_leg = (int(context_length * (config.threshold_pct / 100.0))
               if context_length and context_length > 0 else 10_000)
    return max(0, min(config.listing_max_tokens, pct_leg))


def _bridge_schema(name: str, description: str, properties: dict[str, Any],
                   required: list[str]) -> dict[str, Any]:
    """One OpenAI-style function schema (key order is part of the frozen bytes)."""
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required}}}


_CONNECTIONS_HINT = (
    " Searches also cover the user's connected app accounts, whose tools are hosted and so "
    "never listed here (results named `connectors__<app>__<tool>`); `manage_connections` checks "
    "or connects an account.")


def _search_description(deferred_count: int, listing: Optional[str], listing_form: str,
                        connections_granted: bool = False) -> str:
    """tool_search bridge description with the listing embedded (framing per ``listing_form``).
    ``connections_granted`` adds the one sentence that ties ``connectors__`` names to
    ``manage_connections``; without that tool in the session the sentence would name a tool
    the model cannot call."""
    desc = (
        (f"Search {deferred_count} additional tools that are loaded on demand. "
         if deferred_count else "Search remote connector tools (email, calendars, issue trackers, and more). ")
        + "Send one keyword query per capability you need; returns matching tool names "
        f"and descriptions. Then `{TOOL_DESCRIBE_NAME}` loads schemas and `{TOOL_CALL_NAME}` "
        "invokes. Tools already in your tool list need no search."
        + (_CONNECTIONS_HINT if connections_granted else ""))
    if not listing:
        return desc
    if listing_form == "groups":
        return desc + (
            "\n\nThe servers below are connected and their tools ARE available "
            "through this bridge. For any request in these domains, search "
            "here FIRST — do not claim the capability is unavailable and do "
            "not substitute a generic tool (terminal/browser) without "
            "searching.\n\n" + listing)
    desc += (
        "\n\nEvery tool listed below exists: never call it unavailable, and go straight to "
        f"`{TOOL_DESCRIBE_NAME}` when you see the exact name.")
    if listing_form == "mixed":
        desc += (
            " For servers marked 'names not listed', the tools exist "
            f"too — find them with `{TOOL_SEARCH_NAME}` before "
            "concluding anything is missing.")
    return desc + "\n\n" + listing


def bridge_tool_schemas(deferred_count: int, listing: Optional[str] = None,
                        listing_form: str = "", connections_granted: bool = False) -> list[dict[str, Any]]:
    """Bridge tool schemas injected in place of deferred tools; kept short — every byte is paid
    every turn. ``listing`` is embedded in the tool_search description; per-tool forms say
    "skip search when you see the exact name", "groups" says search is mandatory."""
    return [
        _bridge_schema(
            TOOL_SEARCH_NAME,
            _search_description(deferred_count, listing, listing_form, connections_granted),
            {
                "queries": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "One query per capability: service + action + object keywords (e.g. ['gmail send email', 'github create issue']), never a question; every word must match tool text. Searched in parallel.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Max matches per query (default 5).",
                },
            },
            ["queries"],
        ),
        _bridge_schema(
            TOOL_DESCRIBE_NAME,
            f"Load the full JSON schemas for tools returned by `{TOOL_SEARCH_NAME}`. "
            f"Required before `{TOOL_CALL_NAME}` if a tool's parameters are unknown. "
            "Batch every schema you need into one call.",
            {
                "names": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Exact tool names (as returned by tool_search). A single string is accepted and treated as one name.",
                },
            },
            ["names"],
        ),
        _bridge_schema(
            TOOL_CALL_NAME,
            "Invoke deferred tools: `calls` is an array of {name, arguments}, one entry per "
            "invocation (batch independent calls; results come back in order). Arguments match "
            f"the schema from `{TOOL_DESCRIBE_NAME}`; approvals and hooks apply as usual.",
            {
                "calls": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string", "description": "Exact tool name to invoke."},
                            "arguments": {"type": "object", "description": "Arguments matching the tool schema."},
                        },
                        "required": ["name", "arguments"],
                    },
                    "description": "One or more independent deferred tool invocations.",
                },
            },
            ["calls"],
        ),
    ]


@dataclass
class AssemblyResult:
    """Outcome of one assembly (tests and observability)."""
    tool_defs: list[dict[str, Any]]
    activated: bool
    deferred_count: int = 0
    deferred_tokens: int = 0
    threshold_tokens: int = 0
    # 0 = passthrough; 1 = bridge + per-tool listing; 2 = bare bridge / server summary only.
    tier: int = 0
    listing_form: str = "none"  # "full" | "names" | "mixed" | "groups" | "none"


def assemble_tool_defs(tool_defs: list[dict[str, Any]], *, context_length: Optional[int] = None,
                       config: Optional[ToolSearchConfig] = None) -> AssemblyResult:
    """Tool-defs the model should see: passthrough when inactive, else deferrable tools
    replaced by the three bridge tools. Idempotent — existing bridge tools are stripped first."""
    config = config or load_config()
    incoming = [td for td, name in zip(tool_defs, _tool_def_names(tool_defs))
                if name not in BRIDGE_TOOL_NAMES]
    visible, deferrable = classify_tools(incoming, config.effective_defer_tools)
    connections_granted = connections_in_scope(incoming)
    if not deferrable:
        if should_activate(config, 0, context_length, connections_granted=connections_granted):
            return AssemblyResult(tool_defs=incoming + bridge_tool_schemas(0, connections_granted=connections_granted),
                                  activated=True, tier=2)
        return AssemblyResult(tool_defs=incoming, activated=False)
    deferrable_tokens = estimate_tokens_from_schemas(deferrable)
    if not should_activate(config, deferrable_tokens, context_length):
        return AssemblyResult(
            tool_defs=incoming, activated=False, deferred_count=len(deferrable),
            deferred_tokens=deferrable_tokens,
            threshold_tokens=int((context_length or 0) * (config.threshold_pct / 100.0)), tier=0)
    listing, listing_form = None, "none"
    listing_budget = listing_token_budget(config, context_length)
    if config.listing != "off":
        listing, listing_form = build_catalog_listing_with_form(
            deferrable, max_tokens=listing_budget)
    bridge = bridge_tool_schemas(len(deferrable), listing=listing, listing_form=listing_form,
                                 connections_granted=connections_granted)
    tier = 1 if listing_form in ("full", "names", "mixed") else 2
    logger.info(
        "tool_search activated (tier %d): %d core/visible tools kept, %d deferred "
        "(~%d tokens), listing %s (budget ~%d tokens)",
        tier, len(visible), len(deferrable), deferrable_tokens, listing_form, listing_budget)
    return AssemblyResult(
        tool_defs=visible + bridge, activated=True, deferred_count=len(deferrable),
        deferred_tokens=deferrable_tokens, threshold_tokens=listing_budget,
        tier=tier, listing_form=listing_form)


def is_bridge_tool(name: str) -> bool:
    return name in BRIDGE_TOOL_NAMES


def _clip_description(text: str, cap: int = 500) -> str:
    """Cap a record description, marking the cut so it reads as deliberate.

    A bare slice ends mid-word ("apply exponential bac") and looks like
    corruption; the ellipsis says "there is more — tool_describe has it".
    500 keeps 9 in 10 vendor connector descriptions whole and every first
    sentence (measured p90 575, first-sentence max 329 over 353 tools).
    """
    return text if len(text) <= cap else text[:cap] + "…"


def _shared_tool_record(entry: CatalogEntry) -> dict[str, Any]:
    """One record for the shared ``tools`` map (per-query groups carry names only);
    ``required`` lets the model attempt a trivial call without a ``tool_describe`` round-trip."""
    try:
        required = entry.schema["function"]["parameters"]["required"]
    except (TypeError, KeyError, AttributeError):
        required = []
    return {"source": entry.source, "source_name": entry.source_name,
            "description": _clip_description(entry.description or ""),
            "required": [r[:64] for r in (required if isinstance(required, list) else [])
                         if isinstance(r, str)][:32]}


def _available_source_summary(catalog: list[CatalogEntry]) -> list[dict[str, Any]]:
    """Deterministic summaries of connected and declared unavailable sources."""
    from tools.tool_search_catalog import hidden_declared_sources

    counts = Counter(_listing_group_label(entry.source_name) for entry in catalog)
    rows = [{"name": name, "tool_count": counts[name]} for name in sorted(counts)]
    return sorted(rows + hidden_declared_sources(), key=lambda row: row["name"])


def _string_list_arg(args: dict[str, Any], key: str, *, dedupe: bool, max_items: int,
                     retry_hint: str) -> tuple[Optional[list[str]], Optional[str]]:
    """Read a list-of-strings bridge argument -> ``(items, error_json)``. A bare string (a
    common model slip) is a one-item list; rejects non-lists, all-blank lists, > ``max_items``."""
    raw = args.get(key)
    raw = [raw] if isinstance(raw, str) else raw
    if not isinstance(raw, list):
        return None, tool_error(f"{key} is required and must be an array of strings")
    out: list[str] = []
    for item in raw:
        text = str(item or "").strip()
        if text and (not dedupe or text not in out):
            out.append(text)
    if not out:
        return None, tool_error(f"{key} is required and must contain at least one non-empty string")
    if len(out) > max_items:
        return None, tool_error(f"too many {key}: {len(out)} > max {max_items}. {retry_hint}")
    return out, None


def dispatch_tool_search(args: dict[str, Any], *, current_tool_defs: list[dict[str, Any]],
                         config: Optional[ToolSearchConfig] = None,
                         connector_search: Optional[Any] = None, call: Optional[Any] = None) -> str:
    config = config or load_config()
    queries, err = _string_list_arg(args, "queries", dedupe=False, max_items=_MAX_QUERIES_PER_CALL,
                                    retry_hint="Retry with fewer, more targeted queries.")
    if err:
        _record_search_metric(current_tool_defs, hits=0, outcome="error")
        return err
    raw_limit = args.get("limit")
    limit = (config.search_default_limit if raw_limit is None
             else _clamped_int(raw_limit, config.search_default_limit, 1, config.max_search_limit))
    catalog = build_catalog(_deferrable_in(current_tool_defs))
    loaded_catalog = build_catalog(_loaded_mcp_in(current_tool_defs))  # //// Neoffice — see _loaded_hits
    remote_entries: list[list[CatalogEntry]] = [[] for _ in queries]
    hosted_failure: Optional[str] = None
    if connections_in_scope(current_tool_defs):
        remote_entries, hosted_failure = connector_entries_by_group(
            queries, connector_search=connector_search, call=call)
    results: list[dict[str, Any]] = []
    tools_map: dict[str, dict[str, Any]] = {}
    available_sources = _available_source_summary(catalog)
    for position, query in enumerate(queries):
        corpus = catalog + remote_entries[position]
        hits = search_catalog(corpus, query, limit=limit)
        for h in hits:
            tools_map.setdefault(h.name, _shared_tool_record(h))
        matches = [h.name for h in hits]
        group: dict[str, Any] = {"query": query, "matches": matches}
        # //// Neoffice — loaded tools the query names (see _loaded_hits). A group that has some
        # //// gets no "retry before concluding" hint: the capability is in the tool list.
        loaded = _loaded_hits(corpus, loaded_catalog, query, limit)
        if loaded:
            group["loaded"] = loaded
        # //// END Neoffice ////
        if not matches and not loaded and available_sources:  # //// Neoffice — `not loaded`
            group["available_sources"] = available_sources
            group["hint"] = (
                "This query returned no lexical matches, but the sources above "
                "are connected and their tools remain available. Retry "
                "tool_search with the service name plus a concrete action or "
                "object before concluding the capability is unavailable.")
        results.append(group)
    remote_count = sum(1 for name in tools_map if is_connector_name(name))
    payload: dict[str, Any] = {"queries": queries, "total_available": len(catalog) + remote_count,
                               "results": results, "tools": tools_map}
    if hosted_failure:
        payload["connectors"] = connectors_unavailable(hosted_failure, verb="searched")
    if any("loaded" in group for group in results):  # //// Neoffice — see _loaded_hits
        payload["loaded_note"] = _LOADED_NOTE
    _record_search_metric(current_tool_defs, catalog=catalog, hits=len(tools_map),
                          outcome="connector_unavailable" if hosted_failure else "hits" if tools_map else "no_hits")
    return json.dumps(payload, ensure_ascii=False)


def _record_search_metric(current_tool_defs: list[dict[str, Any]], *, hits: int, outcome: str,
                          catalog: Optional[list[CatalogEntry]] = None) -> None:
    """One ``hermes.tool_search.count`` row: which corpora the search read, never the query."""
    from hermes_cli.observability.shared_metrics_events import record_tool_search

    local = bool(catalog if catalog is not None else _deferrable_in(current_tool_defs))
    hosted = connections_in_scope(current_tool_defs)
    scope = "both" if local and hosted else "connector" if hosted else "local"
    record_tool_search(scope=scope, hits=hits, outcome=outcome)


# //// Neoffice — what tool_describe adds to the schemas it returns: how the described tool is run. Upstream returns the
# //// schemas alone, under the tools' own names, and the model then calls that name; it is not in the session's tool list,
# //// so a constrained decoder turns the call into the listed name nearest to it. On our development instance, 16.12.2026,
# //// a worker that had just read the schema of the credit-note tool called a calculator five times, or the transform
# //// tool, until the loop guard stopped it, its reasoning still saying « let me call the credit note tool ». Over the
# //// last weeks one description in five was never followed by its call. Drop when upstream's answer says it itself.
def _call_with(names: Iterable[str]) -> str:
    """The line that says how the tools just described are run, with the call itself for the first of them."""
    return ("These tools are not in your own tool list: a call by their name comes out as another tool. Run each through "
            f'{TOOL_CALL_NAME}: {{"calls": [{{"name": "{next(iter(names))}", "arguments": {{...}}}}]}}')
# //// END Neoffice ////


def dispatch_tool_describe(args: dict[str, Any], *, current_tool_defs: list[dict[str, Any]],
                           config: Optional[ToolSearchConfig] = None,
                           connector_describe: Optional[Any] = None, call: Optional[Any] = None) -> str:
    config = config or load_config_readonly()
    names, err = _string_list_arg(
        args, "names", dedupe=True, max_items=_MAX_DESCRIBE_NAMES_PER_CALL,
        retry_hint="Retry with fewer names per call.")
    if err:
        return err
    deferrable = _deferrable_in(current_tool_defs)
    by_name = {name: _fn(td) for td, name in zip(deferrable, _tool_def_names(deferrable)) if name}
    remote_schemas, hosted_failure = remote_schemas_for(names, current_tool_defs, connector_describe, call=call)

    tools: dict[str, dict[str, Any]] = {}
    not_found: list[str] = []
    undescribed: list[str] = []
    errors: dict[str, str] = {}
    session_names = session_tool_names(current_tool_defs)
    for name in names:
        fn = by_name.get(name)
        remote_fn = remote_schemas.get(name)
        if fn is not None:
            tools[name] = {"description": fn.get("description", ""),
                           "parameters": fn.get("parameters", {})}
        elif isinstance(remote_fn, dict):
            tools[name] = {"description": str(remote_fn.get("description", "")),
                           "parameters": remote_fn.get("parameters", {})}
        elif is_connector_name(name):
            (undescribed if hosted_failure else not_found).append(name)
        elif unavailable := session_unavailable_error(name, session_names):
            # A core tool absent here, deferred or not: tool_search cannot surface it.
            errors[name] = unavailable
        elif _registry_entry(name) is not None and not is_deferrable_tool_name(
            name, load_config_readonly().effective_defer_tools):
            # Registered but bridge/core/GUI-surface: a real name, wrong door.
            errors[name] = not_deferrable_error(name, session_names)
        else:
            not_found.append(name)
    result: dict[str, Any] = {"tools": tools}
    if tools:  # //// Neoffice — see _call_with
        result["call_with"] = _call_with(tools)
    if not_found:
        result["not_found"] = not_found
        result["hint"] = "Names in not_found are not currently available. Re-run tool_search to refresh."
    if errors:
        result["errors"] = errors
    if hosted_failure:
        result["connectors"] = connectors_unavailable(hosted_failure, verb="described", names=undescribed)
    return json.dumps(result, ensure_ascii=False)


def scoped_deferrable_names(tool_defs: list[dict[str, Any]]) -> frozenset[str]:
    """Deferrable names in the *pre-assembly* ``tool_defs`` of the session scope — the
    universe ``tool_call`` may reach. Gates bridge dispatch AND the executor unwrap so a
    restricted session cannot invoke an out-of-scope tool via the bridge."""
    defer_tools = load_config_readonly().effective_defer_tools
    return frozenset(n for n in _tool_def_names(tool_defs)
                     if n and is_deferrable_tool_name(n, defer_tools))


# //// Neoffice — MCP tool names, the one kind of local tool a batch may hold (#710).
def is_mcp_tool_name(name: Any) -> bool:
    """True for a tool served by an MCP server (``mcp__<server>__<tool>``)."""
    return isinstance(name, str) and name.startswith("mcp__") and name.count("__") >= 2
# //// END Neoffice ////


def out_of_scope_reason(name: str) -> Optional[str]:
    """Fail-fast reason for a registered session-gated GUI tool outside this session's
    scope (#120413). The generic scope block ("not available ... Use tool_search") sends
    the model on a round-trip tool_search can never satisfy — the tool is not in this
    session's catalog at all. Name the missing surface instead. None for anything else
    (the generic message still applies). Fail-open: never raises."""
    try:
        if _registry_toolset(name) in _DIRECT_SURFACE_TOOLSETS:
            return (f"'{name}' needs a desktop-app session with a GUI surface (preview/terminal panes). "
                    "This session has none: use it only from the Hermes desktop app, not via tool_search.")
    except Exception:
        pass
    return None


def scope_block_reason(name: str) -> str:
    """Block message for a ``tool_call`` naming a tool outside the session's scope. A core tool
    (deferred by ``defer:`` or not) names its real reason, since tool_search cannot surface it
    here; anything else keeps the search hint."""
    return (out_of_scope_reason(name)
            or (unavailable_in_session_reason(name)
                if name in _core_tool_names() and _registry_entry(name) is not None else None)
            or f"'{name}' is not available in this session. Use tool_search to find tools you can call.")


def resolve_underlying_call(args: dict[str, Any], session_tool_names: Optional[Iterable[str]] = None,
                            ) -> tuple[Optional[str], dict[str, Any], Optional[str]]:
    """Parse a ``tool_call`` invocation into (underlying_name, args, error_msg).

    Used by:
    * the dispatcher in ``model_tools.handle_function_call``,
    * the display layer (so the activity feed shows the underlying tool),
    * the trajectory recorder.

    A connector-only batch resolves
    to ``(CONNECTOR_BATCH_SENTINEL, {"calls": [...]}, None)``: the batch is
    one dispatch unit owned by the ``model_tools`` bridge branch, and the
    sentinel is what planners/display layers see. A single local entry keeps
    the historical single-tool contract unchanged.

    ``session_tool_names`` is the session's own tool list, when the caller has it. Passed
    through so a core tool this session cannot reach reports *unavailable* rather than
    "call it directly" — the static core list cannot tell the two apart.

    On parse error, returns ``(None, {}, error_message)``.
    """
    entries, err = normalize_tool_call_entries(args)
    if err:
        return None, {}, err

    if len(entries) > 1 and any(not is_connector_name(e["name"]) for e in entries):
        # //// Neoffice — a batch of MCP tools is a dispatch unit too (#710). The model
        # //// asked for two pole tools at once in 56 % of our compta sessions (the chart
        # //// and the doctrine), was refused, and lost a whole turn repeating them one by
        # //// one. MCP tools hold no agent-bound state (no todo store, no session DB, no
        # //// setup callback), the reason upstream keeps local tools on the live agent
        # //// path; each entry still runs through the single-call path (session scope,
        # //// schema probe, hooks) in tools.connectors.dispatch.dispatch_connector_batch.
        # //// Any other local tool in the batch keeps upstream's refusal.
        if all(is_connector_name(e["name"]) or is_mcp_tool_name(e["name"]) for e in entries):
            return CONNECTOR_BATCH_SENTINEL, {"calls": entries}, None
        # //// END Neoffice ////
        return None, {}, local_batch_error(entries)
    if is_connector_name(entries[0]["name"]):
        return CONNECTOR_BATCH_SENTINEL, {"calls": entries}, None

    name = entries[0]["name"]
    raw_args = entries[0]["arguments"]
    unavailable = session_unavailable_error(name, session_tool_names)
    if unavailable:
        return None, {}, unavailable
    if not is_deferrable_tool_name(name, load_config_readonly().effective_defer_tools):
        return None, {}, not_deferrable_error(name, session_tool_names)
    return name, raw_args, None


# //// Neoffice — port of upstream PR #137817 (open on 2026-11-12, fixes #137639): a tool_call that names
# //// a tool THIS session already lists (a core tool, or an MCP tool pinned by tools.tool_search.eager)
# //// is run as the direct call the model meant. Upstream refuses it with « is a directly-listed tool,
# //// call it directly » and the model spends a whole turn re-issuing the same call: 108 refusals in 7
# //// days on our development instance, 2 to 15 a day per pole worker, one model round each. Membership
# //// is read in the session's own tool defs, so the bridge still reaches nothing the session lacks; a
# //// deferred name, a connector, a multi-entry local batch or an out-of-grant name keep their own
# //// answers. Drop this block (and its caller in model_tools) when upstream merges #137817.
def directly_listed_target(args: dict[str, Any],
                           tool_defs: list[dict[str, Any]]) -> Optional[tuple[str, dict[str, Any]]]:
    """``(name, arguments)`` when a ``tool_call`` names a tool this session lists directly, else ``None``."""
    entries, err = normalize_tool_call_entries(args)
    if err or len(entries) != 1:
        return None
    name = entries[0]["name"]
    if is_connector_name(name) or is_deferrable_tool_name(name, load_config_readonly().effective_defer_tools):
        return None
    if name not in frozenset(_tool_def_names(tool_defs)):
        return None
    return name, entries[0]["arguments"]


DIRECT_CALL_NOTE = ("[hermes note: '{name}' is already in your tool list: this tool_call ran it directly. "
                    "Call it by its own name next time, without tool_call or tool_describe.]")
# //// END Neoffice ////


__all__ = [
    "BRIDGE_TOOL_NAMES",
    "CONNECTOR_BATCH_SENTINEL",
    "TOOL_CALL_NAME",
    "TOOL_DESCRIBE_NAME",
    "TOOL_SEARCH_NAME",
    "AssemblyResult",
    "CatalogEntry",
    "ToolSearchConfig",
    "assemble_tool_defs",
    "bridge_tool_schemas",
    "build_catalog",
    "build_catalog_listing_with_form",
    "classify_tools",
    "directly_listed_target",  # //// Neoffice — upstream PR #137817
    "dispatch_tool_describe",
    "dispatch_tool_search",
    "estimate_tokens_from_schemas",
    "is_bridge_tool",
    "is_connector_name",
    "is_deferrable_tool_name",
    "is_mcp_tool_name",  # //// Neoffice — #710
    "listing_token_budget",
    "load_config",
    "normalize_tool_call_entries",
    "out_of_scope_reason",
    "resolve_underlying_call",
    "scope_block_reason",
    "scoped_deferrable_names",
    "search_catalog",
    "should_activate",
    "validate_deferred_call_args",
]
