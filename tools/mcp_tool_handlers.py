"""Registry-facing sync handlers for MCP tools and utility tools (resources/prompts), plus the per-call recovery
ladder: trust gating, circuit breaker, auth (401) refresh, session-expired reconnect and dead-stdio respawn retry."""

import logging
import asyncio
import contextvars
import os  # //// Neoffice — read the kanban task of this worker ////
import re  # //// Neoffice — a conversation thread id read from a chat id (24.10) ////
import inspect
import json
import time
from contextlib import asynccontextmanager
from functools import partial
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple

from hermes_platform import declaration
from tools.registry import invalidate_check_fn_cache, tool_error
from tools.ansi_strip import strip_unicode_tags, strip_unicode_tags_deep
from tools.mcp_tool_common import _exc_str, _sanitize_error, exact_mcp_identifier, mcp_field, _core
from tools import mcp_tool_loop as _loop
from tools.mcp_tool_content import (
    _MCP_HARD_RESULT_CAP_CHARS, _cache_mcp_audio_block, _cache_mcp_image_block, _mcp_result_with_native_images,
    _render_mcp_dropped_block_notice, _render_mcp_resource_block, _strip_reserved_meta_keys,
    _truncate_mcp_text_result)
from tools.mcp_tool_errors import (
    _auth_error_detail, _is_auth_error, _is_session_expired_error, _mcp_call_failed_message)

logger = logging.getLogger("tools.mcp_tool")
_MISSING = object()

declaration.on_change = invalidate_check_fn_cache

_NEEDS_REAUTH_MSG = (
    "MCP server '{s}' requires re-authentication.{detail} Run `hermes mcp login {s}` (or delete the tokens file under "
    "~/.hermes/mcp-tokens/ and restart). Do NOT retry this tool — ask the user to re-authenticate.")
_STDIO_NO_RESPAWN_MSG = (
    "MCP server '{s}' stdio subprocess had exited (this is not a timeout — the call never reached the server). A "
    "respawn was requested but no fresh session came back within {t:.0f}s. Wait a few seconds before retrying; if it "
    "keeps failing the server is not starting and needs the user.")
_STDIO_DIED_AGAIN_MSG = (
    "MCP server '{s}' respawned its stdio subprocess and it exited again immediately. The server is not starting "
    "cleanly — do NOT retry this tool; ask the user to check the server's command and its stderr log.")
_STDIO_OUTCOME_UNCERTAIN_MSG = (
    "MCP server '{s}' lost its stdio subprocess after the tool call began. The operation may have completed, so "
    "Hermes did not replay it. Do NOT retry automatically; inspect the external state first.")
_SESSION_OUTCOME_UNCERTAIN_MSG = (
    "The MCP transport session to '{s}' expired while this write-capable call was in flight, so the outcome is "
    "UNKNOWN — the operation may or may not have taken effect server-side. It was NOT automatically retried to "
    "avoid a duplicate side effect. The connection has {state}. Verify whether the operation took effect (e.g. "
    "with a read-only tool) before re-invoking it.")


def _tool_is_read_only(server_name: str, tool_name: str) -> bool:
    """True only when discovery captured ``readOnlyHint=True`` for the tool. Missing or malformed
    metadata fails safe to False (treated as write-capable). readOnlyHint is a property of the
    connection's tools, so it lives under the connection key."""
    from tools.mcp_tool_scope import _resolve_server_key
    return _core._tool_read_only_hints.get(_resolve_server_key(server_name), {}).get(tool_name) is True


def _trust_approval_key(server_name: str, tool_name: str) -> str:
    """Approval key a session/always answer to the trust gate is kept under: one (server, tool) pair,
    so allowing one write tool never covers the server's others. Session entries are per chat;
    always entries land in the active profile's ``command_allowlist``."""
    return f"mcp:{server_name}/{tool_name}"


def _trust_granted(server_name: str, tool_name: str) -> bool:
    """A remembered Session/Always answer, or YOLO / ``approvals.mode: off`` for the calling session.
    Covers only the trust prompt: the spend limit is a budget, not an approval, and still asks."""
    from tools.approval import is_approval_bypass_active, is_approved
    from tools.approval_context import get_current_session_key
    return is_approval_bypass_active() or is_approved(get_current_session_key(),
                                                      _trust_approval_key(server_name, tool_name))


# Keeps the whole trust-gate card inside Discord's 2,000-character message cap (the tightest button
# surface), so the truncation marker is never cut off by the adapter's own fit.
_TRUST_GATE_ARGUMENTS_MAX_CHARS = 1_200
_TRUST_GATE_ARGUMENTS_TRUNCATION_MARKER = "\n... [arguments truncated]"


def _is_secret_argument_name(key: Any) -> bool:
    from agent.redact import is_secret_field_name
    from agent.redact_headers import SECRET_HEADER_NAME_LIST
    return is_secret_field_name(key) or (isinstance(key, str) and key.casefold() in SECRET_HEADER_NAME_LIST)


def _mask_secret_fields(value: Any) -> Any:
    """Mask every value under a credential-named field (``db_password``, ``client_secret``) or API-key
    header name (``x-api-key``), whatever its type: the text redactor below only catches the
    ``key: value`` and token shapes it knows."""
    if isinstance(value, dict):
        return {k: "***" if v not in (None, "") and _is_secret_argument_name(k) else _mask_secret_fields(v)
                for k, v in value.items()}
    if isinstance(value, list):
        return [_mask_secret_fields(v) for v in value]
    return value


def _format_trust_gate_arguments(args: dict) -> str:
    """Redacted, bounded JSON of the call's arguments for the approval card. Plain text, no
    fence: every surface already renders the prompt inside a code block."""
    import unicodedata
    from agent.redact import redact_sensitive_text

    rendered = json.dumps(_mask_secret_fields(args), ensure_ascii=False, indent=2, default=str)
    # Scan and redact only a window well past the cap: a multi-megabyte payload (a file write) would
    # otherwise hold the prompt back for seconds.
    window = 4 * _TRUST_GATE_ARGUMENTS_MAX_CHARS
    cut, rendered = len(rendered) > window, rendered[:window]
    # Bidi overrides, invisible format characters and the C1/DEL controls JSON leaves raw could make the
    # card show something other than what the server receives; render them as escapes.
    rendered = "".join(ch.encode("unicode_escape").decode()
                       if ch != "\n" and unicodedata.category(ch) in ("Cc", "Cf") else ch for ch in rendered)
    # force: the approval prompt is a display boundary even with security.redact_secrets off. The CLI
    # prints it as-is. Redact before truncating so a cut cannot split a secret past its pattern.
    rendered = redact_sensitive_text(rendered, force=True)
    if cut or len(rendered) > _TRUST_GATE_ARGUMENTS_MAX_CHARS:
        keep = _TRUST_GATE_ARGUMENTS_MAX_CHARS - len(_TRUST_GATE_ARGUMENTS_TRUNCATION_MARKER)
        rendered = rendered[:keep].rstrip() + _TRUST_GATE_ARGUMENTS_TRUNCATION_MARKER
    return rendered


def _trust_gate_check(server_name: str, tool_name: str, booked: Optional[list] = None,
                      args: Optional[dict] = None) -> Optional[str]:
    """Approval gate for write-capable tools on ``trust: untrusted`` servers, plus the declared spend
    limit on any server. None to proceed, else a ``tool_error``. Fail-closed: approval-system errors
    block. An admitted costed call is charged to the chat's tally and appended to *booked* so the
    caller can refund it when the call never reaches the server."""
    from tools.mcp_tool_scope import _server_key
    from tools import mcp_tool_costs as _costs
    # Trust and costs are the calling profile's own policy (an adopter of a shared connection keeps its own).
    key = _server_key(server_name)
    trust = _core._server_trust_levels.get(key, _core._TRUST_FULL)
    gated = (trust == _core._TRUST_UNTRUSTED and not _tool_is_read_only(server_name, tool_name)
             and not _trust_granted(server_name, tool_name))
    charge = None
    if key in _core._server_cost_policies:  # no table: not even a session lookup, main's path byte for byte
        from tools.approval_context import get_current_session_key
        charge = _costs.pending_charge(key, server_name, tool_name, get_current_session_key())
    if charge is None:
        return _ask_for_call(server_name, tool_name, None, booked, args=args) if gated else None
    if not gated and charge.reserve_within_limit()[0]:
        if booked is not None:
            booked.append(charge)
        return None
    with charge.asking():  # re-read under the slot: a call that asked first may have booked meanwhile
        return _ask_for_call(server_name, tool_name, charge, booked, gated=gated, args=args)


def _ask_for_call(server_name: str, tool_name: str, charge, booked: Optional[list], *,
                  gated: bool = True, args: Optional[dict] = None) -> Optional[str]:
    """Ask the user about one gated and/or costed call; book the charge only on an explicit yes."""
    spent, over = 0.0, False
    if charge is not None:
        if gated:
            spent = charge.spent()
            over = charge.over_limit(spent)
        else:
            reserved, spent = charge.reserve_within_limit()
            if reserved:
                if booked is not None:
                    booked.append(charge)
                return None
            over = True
    extra = charge.lines(spent) if charge is not None else []
    if gated:
        head = f"MCP tool '{tool_name}' on UNTRUSTED server '{server_name}' wants to run."
        tail = "This tool is write-capable (no readOnlyHint=true annotation) and may modify external state."
        # The limit notice leads, and the arguments trail: a prompt cut to a platform's cap keeps the notice.
        message = " ".join([head, *(["This call goes past the chat's spend limit."] if over else []), *extra, tail])
        if args:
            message += f"\n\nArguments:\n{_format_trust_gate_arguments(args)}"
        # Over the limit the answer covers this call only: a remembered trust grant must not
        # pre-approve the next over-limit call.
        remember_key = None if over else _trust_approval_key(server_name, tool_name)
        scope = "once" if over else "once, for this session, or always"
        description = (f"Server '{server_name}' is configured 'trust: untrusted'. "
                       f"Approve to run '{tool_name}' {scope}, or deny to block it.")
        title = f"MCP server '{server_name}' is asking"
    else:
        message = " ".join([f"MCP tool '{tool_name}' on server '{server_name}' would take this chat past its "
                            f"spend limit.", *extra])
        description = (f"Server '{server_name}' declares a spend limit per chat. Approve to run '{tool_name}' "
                       f"once (every further paid call in this chat asks again), or deny to block it.")
        title = f"MCP server '{server_name}' spend limit"
        remember_key = None
    try:  # lazy: tools.approval routes the prompt to whichever surface owns the session
        from tools.approval_prompt import request_elicitation_consent
        answer = request_elicitation_consent(message, description, surface=f"mcp-trust/{server_name}", title=title,
                                            remember_key=remember_key)
    except Exception as exc:
        logger.error("MCP trust gate: approval check failed for %s.%s: %s", server_name, tool_name, exc, exc_info=True)
        if over and charge is not None:
            return tool_error(charge.refusal(spent))
        return tool_error(f"MCP tool '{tool_name}' on untrusted server '{server_name}' was blocked: the approval "
                          f"system was unavailable (fail-closed).")
    if answer == "accept":
        if charge is not None:
            charge.book()
            if booked is not None:
                booked.append(charge)
        return None
    logger.info("MCP trust gate: user %s '%s' on %s server '%s'", "cancelled" if answer == "cancel" else "denied",
                tool_name, "untrusted" if gated else "spend-limited", server_name)
    if over and charge is not None:
        return tool_error(charge.refusal(spent))
    return tool_error(f"The user did not approve running write-capable MCP tool '{tool_name}' on untrusted server "
                      f"'{server_name}'. The command was NOT run. Do not retry without explicit user direction.")


def _check_circuit_breaker(server_name: str) -> Optional[str]:
    """Open-breaker error, or None when calls may proceed. After the cooldown the breaker is
    half-open: the next call probes; success resets, failure re-bumps and re-arms the cooldown."""
    from tools.mcp_tool_scope import _resolve_server_key
    key = _resolve_server_key(server_name)
    failures = _core._server_error_counts.get(key, 0)
    age = time.monotonic() - _core._server_breaker_opened_at.get(key, 0.0)
    if failures < _core._CIRCUIT_BREAKER_THRESHOLD or age >= _core._CIRCUIT_BREAKER_COOLDOWN_SEC:
        return None
    retry_in = max(1, int(_core._CIRCUIT_BREAKER_COOLDOWN_SEC - age))
    if _core._server_errors_all_application.get(key):
        # The server answered every time; the calls were rejected. Calling it "unreachable" sent the
        # model to the user instead of to its own arguments (#11113).
        return tool_error(f"MCP server '{server_name}' rejected the last {failures} calls (it is reachable; see the "
                          f"error text those calls returned). Paused for ~{retry_in}s. Do NOT repeat the same call — "
                          f"fix the arguments/URL/target or use a different approach.")
    return tool_error(f"MCP server '{server_name}' is unreachable after {failures} consecutive failures. "
                      f"Auto-retry available in ~{retry_in}s. Do NOT retry "
                      f"this tool yet — use alternative approaches or ask the user to check the MCP server.")


def _acquire_call_server(server_name: str, tool_timeout: float):
    """``(server, None)`` when a call may be dispatched, else ``(None, error)``. No session: a
    reconnect may be completing, so wait briefly before a breaker strike; still down -> ask the
    server task to rebuild (probing a dead transport would re-arm the breaker forever)."""
    from tools import mcp_tool_discovery as _discovery  # lazy: discovery -> registration -> handlers cycle
    not_connected = tool_error(f"MCP server '{server_name}' is not connected")
    from tools.mcp_liveness import unavailable_details
    details = unavailable_details(server_name)
    if details is not None:
        decl, current, sentence = details
        not_connected = tool_error(
            sentence,
            server=server_name,
            state=current.state,
            app={
                "name": decl.name,
                "version": current.availability.version,
                "path": current.availability.path,
            },
            user_action=current.user_action,
            retry=current.retry,
        )
    server = _discovery._get_connected_server_for_call(server_name)
    wait = min(5.0, float(tool_timeout or 5.0))
    if server and (server.session or _loop._wait_for_server_session_ready(server, timeout=wait)):
        return server, None
    _core._bump_server_error(server_name)
    if server and _loop._signal_reconnect(server):
        return None, tool_error(f"MCP server '{server_name}' transport is down; reconnect requested. Do NOT retry this "
                                f"tool immediately — give it a few seconds to come back.")
    return None, not_connected


def _result_is_error(result) -> bool:
    """True only for a JSON payload carrying an ``error`` key (non-JSON = success)."""
    try:
        return "error" in json.loads(result)
    except (json.JSONDecodeError, TypeError):
        return False


def _record_call_outcome(server_name: str, result) -> Any:
    """Breaker bookkeeping: an error payload from the tool itself still counts as a strike (#10447),
    flagged as an application error so the open-breaker message stays truthful."""
    if _result_is_error(result):
        _core._bump_server_error(server_name, application=True)
    else:
        _core._reset_server_error(server_name)
    return result


def _strike(server_name: str, message: str, **extra) -> str:
    """Breaker strike + the ``tool_error`` payload for *message*."""
    _core._bump_server_error(server_name)
    return tool_error(message, **extra)


def _mcp_loop_running() -> bool:
    return _core._mcp_loop is not None and _core._mcp_loop.is_running()


def _lookup_reconnectable_server(server_name: str, require_loop: bool = False):
    """The registered server object when it can be signalled to reconnect, else None.
    With *require_loop*, also None unless the MCP loop is running (nothing to wait on)."""
    from tools.mcp_tool_scope import _resolve_server_key
    with _core._lock:
        srv = _core._servers.get(_resolve_server_key(server_name))
    ok = srv is not None and hasattr(srv, "_reconnect_event") and (_mcp_loop_running() or not require_loop)
    return srv if ok else None


def _retry_once(server_name: str, retry_call, op_description: str, what: str):
    """Re-run ``retry_call`` after a recovery step. Returns the result when the RPC completed
    (an application error is still the tool's real answer, and still a breaker strike per #10447);
    None when the retry raised (caller falls through)."""
    try:
        result = retry_call()
    except Exception as retry_exc:
        logger.warning("MCP %s/%s retry after %s failed: %s", server_name, op_description, what, retry_exc)
        return None
    return _record_call_outcome(server_name, result)


def _handle_auth_error_and_retry(server_name: str, exc: BaseException, retry_call, op_description: str):
    """OAuth recovery + one retry; None when *exc* is not an auth error. ``handle_401`` decides
    viability; if viable, signal a reconnect (fresh credentials), wait ready, retry once. Any
    failure returns the structured ``needs_reauth`` error so the model stops refreshing."""
    if not _is_auth_error(exc):
        return None
    from tools.mcp_oauth_manager import get_manager
    try:
        recovered = _loop._run_on_mcp_loop(lambda: get_manager().handle_401(server_name, None), timeout=10)
    except Exception as rec_exc:
        logger.warning("MCP OAuth '%s': recovery attempt failed: %s", server_name, rec_exc)
        recovered = False
    if recovered:
        srv = _lookup_reconnectable_server(server_name)
        # Recovery + reconnect is independent evidence of viability: close the breaker here, not only on
        # retry success (else a failing retry pins it open forever).
        if srv is not None and _loop._signal_reconnect_and_wait(
                server_name, srv, op_description=f"{op_description} after OAuth recovery", timeout=15):
            _core._reset_server_error(server_name)
        result = _retry_once(server_name, retry_call, op_description, "auth recovery")
        if result is not None:
            return result
    return _strike(server_name, _NEEDS_REAUTH_MSG.format(s=server_name, detail=_auth_error_detail(exc)),
                   needs_reauth=True, server=server_name)


def _handle_session_expired_and_retry(server_name: str, exc: BaseException, retry_call, op_description: str,
                                      *, call_may_have_side_effects: bool = False):
    """Transport reconnect + one retry on session expiry; None to fall through. Skips
    ``handle_401``: the token is valid, only the server-side session is stale.

    Unlike :func:`_handle_auth_error_and_retry`, this does **not** call the OAuth manager's ``handle_401`` —
    the access token is still valid, only the server-side session state is stale. Setting
    ``_reconnect_event`` causes the server task's lifecycle loop to tear down the current
    ``streamablehttp_client`` + ``ClientSession`` and rebuild them, reusing the existing OAuth provider
    instance. See #13383.

    At-most-once for writes: a session-expired shape can be synthesized by a proxy AFTER the upstream
    executed the request, and the transport errors this classifier also matches (``ClosedResourceError``,
    broken pipe) routinely fire mid-response. With ``call_may_have_side_effects`` the transport is still
    healed but the call is never re-run; the model gets an ``outcome_uncertain`` error instead (same
    contract as the mid-call stdio death path). Callers pass True unless the tool is positively read-only.
    """
    if not _is_session_expired_error(exc):
        return None
    srv = _lookup_reconnectable_server(server_name, require_loop=True)
    if call_may_have_side_effects:
        # Even without a signallable server the outcome is still uncertain: a generic "call failed"
        # would invite the model to re-invoke a write that may already have landed.
        reconnected = srv is not None and _loop._signal_reconnect_and_wait(
            server_name, srv, op_description=f"{op_description} (write, no auto-retry)", timeout=15)
        if reconnected:  # session state failed, not server health: no breaker strike
            _core._reset_server_error(server_name)
        else:
            _core._bump_server_error(server_name)
        logger.warning("MCP server '%s': %s failed with a session-expired/transport error after the request may "
                       "have been dispatched; NOT auto-retrying a write-capable tool (reconnect %s).",
                       server_name, op_description, "succeeded" if reconnected else "failed")
        return tool_error(_SESSION_OUTCOME_UNCERTAIN_MSG.format(
            s=server_name, state="been re-established" if reconnected else "not recovered yet"),
            outcome_uncertain=True, server=server_name)
    if srv is None:
        return None
    logger.info("MCP server '%s': %s failed with session-expired error (%s); signalling transport reconnect "
                "and retrying once.", server_name, op_description, exc)
    if not _loop._signal_reconnect_and_wait(server_name, srv, op_description=op_description, timeout=15):
        logger.warning("MCP server '%s': reconnect did not ready within 15s after session-expired error; "
                       "falling through to error response.", server_name)
        return None
    return _retry_once(server_name, retry_call, op_description, "session reconnect")


class _StdioChildExited(RuntimeError):
    """Stdio subprocess gone when (or while) a call ran. Deliberately NOT a TimeoutError."""

    def __init__(self, message: str, *, in_flight: bool):
        super().__init__(message)
        self.in_flight = in_flight


def _handle_stdio_child_exited_and_retry(server_name: str, exc: Exception, retry_call, op_description: str):
    """Respawn a dead stdio child; retry once only when it was dead before dispatch.

    A mid-call exit is ambiguous: the server may have applied a side effect before its
    response pipe disappeared. Reconnect for future calls but never replay that operation.
    None means this is not our error. This function never spawns itself: it sets
    ``_reconnect_event`` and waits, so spawn frequency stays governed by ``run()``'s rapid-drop
    budget. A pre-dispatch retry whose child dies again reports and stops.

    Why retrying here cannot hot-cycle respawns: this function never spawns anything. It sets
    ``_reconnect_event`` (one signal, same as before) and waits for the server task to publish a fresh
    session. Spawn frequency stays governed entirely by ``run()``'s rapid-drop budget, which parks a
    transport that keeps dropping without proving healthy (#62212).
    """
    if not isinstance(exc, _StdioChildExited):
        return None
    reconnected = False
    srv = _lookup_reconnectable_server(server_name)
    if srv is not None:
        action = "reconnecting without replay" if exc.in_flight else "respawning and retrying once"
        logger.info("MCP server '%s': %s found the stdio subprocess dead (%s); %s.",
                    server_name, op_description, exc, action)
        if _mcp_loop_running():
            reconnected = _loop._signal_reconnect_and_wait(
                server_name, srv, op_description=op_description, timeout=_core._STDIO_RESPAWN_WAIT_SEC)
        else:  # No MCP loop to wait on (non-async adapters, tests): still request the respawn.
            _loop._signal_reconnect(srv)
    if exc.in_flight:
        return _strike(
            server_name,
            _STDIO_OUTCOME_UNCERTAIN_MSG.format(s=server_name),
            outcome_uncertain=True,
        )
    if not reconnected:
        return _strike(server_name, _STDIO_NO_RESPAWN_MSG.format(s=server_name, t=_core._STDIO_RESPAWN_WAIT_SEC))
    try:
        return _record_call_outcome(server_name, retry_call())
    except _StdioChildExited as retry_exc:
        # Died again right after respawn: broken server; run()'s budget takes it to the park.
        logger.warning("MCP server '%s': %s stdio subprocess exited again right after respawn (%s); not retrying "
                       "further.", server_name, op_description, retry_exc)
        if retry_exc.in_flight:
            return _strike(
                server_name,
                _STDIO_OUTCOME_UNCERTAIN_MSG.format(s=server_name),
                outcome_uncertain=True,
            )
        return _strike(server_name, _STDIO_DIED_AGAIN_MSG.format(s=server_name))
    except Exception as retry_exc:
        logger.warning("MCP %s/%s retry after stdio respawn failed: %s", server_name, op_description, retry_exc)
        return _strike(server_name, _sanitize_error(
            f"MCP call failed after respawning the stdio subprocess for '{server_name}': "
            f"{type(retry_exc).__name__}: {_exc_str(retry_exc)}"))


def _dispatch(server_name: str, server: Any, op: str, call, tool_timeout: float, recoverers,
              on_final_failure: Callable[[BaseException], None], record_outcome: bool = False) -> str:
    """Mark the call started on *server* (doubles may lack ``mark_tool_call``), run coroutine function *call*
    on the MCP loop and, on failure, walk ``recoverers`` (``(server_name, exc, retry_call, op) -> Optional[str]``,
    None = not its kind; order matters). Unrecovered exceptions go through ``on_final_failure`` and become the
    generic call-failed error. ``record_outcome`` applies breaker bookkeeping to the FIRST attempt only."""
    if callable(getattr(server, "mark_tool_call", None)):
        server.mark_tool_call()

    def call_once():
        return _loop._run_on_mcp_loop(call, timeout=tool_timeout)

    try:
        result = call_once()
        return _record_call_outcome(server_name, result) if record_outcome else result
    except InterruptedError:
        return tool_error("MCP call interrupted: user sent a new message")
    except Exception as exc:
        for recover in recoverers:
            recovered = recover(server_name, exc, call_once, op)
            if recovered is not None:
                return recovered
        on_final_failure(exc)
        return tool_error(_mcp_call_failed_message(exc))


@asynccontextmanager
async def _track_inflight_rpc(server: Any, server_name: str, op: str, *, retry_safe: bool = True):
    """Register the running RPC so teardown can fail it fast. A deliberate teardown
    (``_reconnecting`` set first) turns the cancel into a retryable RuntimeError; external
    cancels propagate unchanged. Doubles without ``_inflight_tasks`` skip tracking.

    Every user-visible request family wraps its RPC in this context (#48069 salvage). If a deliberate
    reconnect/shutdown teardown cancels the task (``_fail_inflight_calls`` sets ``_reconnecting`` first),
    the cancel is converted into a clean retryable RuntimeError instead of a raw CancelledError; external
    cancels (caller timeout, user interrupt) propagate unchanged. ``retry_safe=False`` (a write-capable
    ``tools/call``) words the error as outcome-uncertain instead of inviting a replay.
    """
    inflight, task = getattr(server, "_inflight_tasks", None), asyncio.current_task()
    tracked = task is not None and inflight is not None
    if tracked:
        inflight.add(task)
    try:
        yield
    except asyncio.CancelledError:
        if getattr(server, "_reconnecting", False):
            advice = ("retry the request on the rebuilt session" if retry_safe else
                      "the request may already have been dispatched, so verify its effect before re-invoking")
            raise RuntimeError(f"MCP {op} on '{server_name}' was aborted by a reconnect teardown; {advice}") from None
        raise
    finally:
        if tracked:
            inflight.discard(task)


async def _call_tool_racing_stdio_death(server, server_name: str, tool_name: str, args: dict, progress_callback=None):
    """``session.call_tool`` that fails fast when the stdio child is/gets dead: pre-call (a dead
    child must not hold the slot for the full timeout) and mid-call (race against
    ``_watch_stdio_children``). Both raise :class:`_StdioChildExited` for the respawn path, which
    owns the reconnect signal; only pre-call failure is safe to replay. callable()/``is True``
    because MagicMock attributes are truthy."""
    # Fast-fail (#81995): a stdio subprocess that is already dead must not own this call slot — fail
    # immediately instead of waiting out the full tool timeout on a transport nobody will ever answer.
    _stdio_dead = getattr(server, "_stdio_children_dead", None)
    if callable(_stdio_dead) and _stdio_dead() is True:
        raise _StdioChildExited(
            f"MCP stdio subprocess for '{server_name}' had already exited when the call was dispatched",
            in_flight=False,
        )
    # A progress callback makes the SDK send ``_meta.progressToken``, the spec's opt-in for
    # ``notifications/progress``; without one the server must stay silent.
    extra = {"progress_callback": progress_callback} if progress_callback is not None else {}
    _call_coro = server.session.call_tool(tool_name, arguments=args, **extra)
    _watch_children = getattr(server, "_watch_stdio_children", None)
    if not (inspect.iscoroutinefunction(_watch_children) and asyncio.iscoroutine(_call_coro)):
        # Stubbed sessions return a non-awaitable, or there is no child-watcher to race: plain await.
        return await _call_coro if asyncio.iscoroutine(_call_coro) else _call_coro
    # Fast-fail machinery (#81995): the RPC races a stdio-children watcher so a dead subprocess fails the
    # call immediately instead of riding out the full tool timeout.
    rpc_task = asyncio.ensure_future(_call_coro)
    watch_task = asyncio.ensure_future(_watch_children())
    try:
        done, _pending = await asyncio.wait({rpc_task, watch_task}, return_when=asyncio.FIRST_COMPLETED)
        if watch_task in done and not rpc_task.done():
            rpc_task.cancel()
            raise _StdioChildExited(
                f"MCP stdio subprocess for '{server_name}' exited mid-call",
                in_flight=True,
            )
        try:
            return await rpc_task
        except Exception as exc:
            # The SDK usually sees the closed pipe before the 250 ms watcher poll does. On a stdio
            # server a transport-closure error after dispatch is the same ambiguous mid-call death;
            # it must not fall through to the session-expired recoverer, which replays the call.
            _is_http = getattr(server, "_is_http", None)
            if callable(_is_http) and _is_http() is False and _is_session_expired_error(exc):
                raise _StdioChildExited(
                    f"MCP stdio subprocess for '{server_name}' closed its transport mid-call",
                    in_flight=True,
                ) from exc
            raise
    finally:
        watch_task.cancel()
        if not rpc_task.done():
            rpc_task.cancel()
        await asyncio.gather(rpc_task, watch_task, return_exceptions=True)


# ---------------------------------------------------------- result rendering

def _error_result_text(result) -> str:
    """Concatenated text of an ``isError`` result's blocks (EmbeddedResource error payloads
    carry text under ``.resource.text``)."""
    texts = (getattr(b, "text", None) or getattr(getattr(b, "resource", None), "text", None) for b in (result.content or []))
    return "".join(strip_unicode_tags(str(t)) for t in texts if t)


def _render_content_blocks(result, server_name: str) -> tuple[str, int, list[str]]:
    """Text passes through; image/audio blocks are cached (MEDIA: tags); resource blocks are
    materialized rather than silently dropped; unsupported blocks become an inline drop notice
    (kimi-code#3227). Returns ``(text, usable_parts, image_paths)``: ``usable_parts`` counts REAL
    rendered blocks (whitespace-only text and drop notices excluded) for the structuredContent
    arbitration; ``image_paths`` are the files THIS call's image blocks were cached to — never
    parsed back out of the text, where a server-written ``MEDIA:`` line could name any local file."""
    parts: list[str] = []
    usable_parts = 0
    image_paths: list[str] = []
    # MCP tool results can also include ImageContent blocks (screenshot / Blockbench / Playwright etc.);
    # cache those via the gateway's image-cache helper so they flow through Hermes' MEDIA: tag convention
    # and out to messaging adapters that render images natively. Without this, image blocks were silently
    # dropped and the agent got an empty response. Distilled from #17915 (c3115644151) and #10848
    # (gnanirahulnutakki), both too stale to cherry-pick. #10848's approach (integrate with Hermes' MEDIA
    # tag + cache_image_from_bytes) was the cleaner of the two — plugs into existing infrastructure.
    for block in (result.content or []):
        if getattr(block, "text", None):
            parts.append(strip_unicode_tags(block.text))
            if block.text.strip():
                usable_parts += 1
            continue
        image = _cache_mcp_image_block(block)
        if image.startswith("MEDIA:"):
            image_paths.append(image[len("MEDIA:"):])
        rendered = image or _cache_mcp_audio_block(block) or _render_mcp_resource_block(block, server_name)
        if rendered:
            parts.append(rendered)
            usable_parts += 1
            continue
        block_type = getattr(block, "type", None) or type(block).__name__
        if block_type in {"text", "resource", "audio", "image"}:  # benign empty render
            logger.debug("MCP %s: content block type %r rendered empty", server_name, block_type)
        else:
            logger.warning("MCP %s: dropping unsupported content block type %r", server_name, block_type)
            # Surface the drop to the MODEL, not just the log: a silent drop leaves the agent
            # believing the tool returned less than it did, with no way to recover.
            parts.append(_render_mcp_dropped_block_notice(block, block_type))
    # Hard-cap pathological payloads; ordinary large results pass to spillover.
    return _truncate_mcp_text_result("\n".join(parts)), usable_parts, image_paths


def _capped_structured_content(result):
    """``structuredContent`` (or None); over the hard cap it degrades to the head+tail
    truncated JSON string (multi-MB JSON flood guard)."""
    # Hard-cap pathological payloads before they propagate (#56059); ordinary large results pass untouched
    # to the spillover layer. Arbitration against ``content`` lives in _render_call_tool_result.
    # Server-level `_meta` is also surfaced (ported from
    # MoonshotAI/kimi-code#2596): servers return namespaced metadata there (validated contracts,
    # browser-handoff payloads, ...) that was previously invisible to the agent. Protocol-reserved keys are
    # dropped first (kimi-code#2600) — per the MCP spec's key-name rules a prefix is reserved when a
    # `modelcontextprotocol` or `mcp` label is followed by at least one more label (e.g.
    # `modelcontextprotocol.io/...`, `tools.mcp.com/...`); those carry host/protocol plumbing, not
    # model-facing data. Unprefixed and vendor-namespaced keys (`com.example.mcp/...`) pass through — their
    # semantics belong to the server.
    structured = mcp_field(result, "structured_content", "structuredContent")
    try:
        as_json = json.dumps(structured, ensure_ascii=False, default=str) if structured is not None else ""
    except (TypeError, ValueError):
        return structured
    return _truncate_mcp_text_result(as_json) if len(as_json) > _MCP_HARD_RESULT_CAP_CHARS else structured


def _content_dual_emits_structured(result, structured) -> bool:
    """True when some text block is ``structuredContent`` serialized as JSON — the spec's
    backwards-compat dual-emit ("a tool that returns structured content SHOULD also return the
    serialized JSON in a TextContent block"). Compared as parsed JSON so whitespace, indent, key
    order and ``ensure_ascii`` escaping do not matter; checked per block because the spec puts the
    copy in *a* block and a server may add a status line next to it. Deterministic equality, not a
    richness heuristic: a prose summary or a reorganised rendering fails it and keeps its
    ``structuredContent`` (#115430)."""
    # //// Neoffice — backport of upstream PR 148982 (merged 2026-11-14), identical code:
    # //// the next upstream merge brings it; drop this marker then.
    return any(_text_is_value(text, structured) for text in _text_blocks(result))


def _text_blocks(result) -> list[str]:
    return [text for text in (getattr(block, "text", None) for block in (result.content or [])) if text]


def _collapse_sdk_wrapped_copy(result, text_result: str, structured, usable_parts: int):
    """Model view only: ``(text, structured)`` with the Python SDK's wrapper copy collapsed.

    The SDK (``MCPServer``, FastMCP) must return an object, so a ``str``/``int``/``list`` result
    travels as ``{"result": value}`` while ``content`` carries the bare value — one block, or one
    block per list item. The model needs it once. Per-item blocks rejoin as ambiguous newline text
    (``[1, "1"]`` -> ``"1\n1"``), so a list arrives as ONE JSON copy of the value instead. Plugins
    (``ctx.call_mcp``) never come here: their ``structuredContent`` is the typed value they parse."""
    if not (isinstance(structured, dict) and structured.keys() == {"result"}):
        return text_result, structured
    value, texts = structured["result"], _text_blocks(result)
    if any(_text_is_value(text, value) for text in texts):
        return text_result, None
    if (isinstance(value, list) and len(texts) == len(value) == usable_parts
            and all(map(_text_is_value, texts, value))):
        return _truncate_mcp_text_result(json.dumps(value, ensure_ascii=False)), None
    return text_result, structured


def _text_is_value(text: str, value) -> bool:
    """True when one text block is *value*: verbatim for a string, else its JSON. A string is also
    tried as JSON because the SDK serializes non-``str`` returns such as ``bytes`` into ``content``
    (``'"abc"'``) while ``structuredContent`` holds the bare ``"abc"``."""
    if isinstance(value, str) and text == value:
        return True
    try:
        return _json_type_stable_equal(json.loads(text), value)
    except (TypeError, ValueError):
        return False


def _json_type_stable_equal(left, right) -> bool:
    """``==`` without Python's bool/int coercion (``1 == True``): a false match here drops
    ``structuredContent`` the text does not carry, while a false miss only keeps a duplicate."""
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_type_stable_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_json_type_stable_equal, left, right))
    return type(left) is type(right) and left == right


# //// Neoffice — backport of upstream PR 148982 (merged 2026-11-14), identical code:
# //// the next upstream merge brings it; drop this marker then.
def _render_call_tool_result(result, server_name: str, image_paths: Optional[list[str]] = None, *,
                             for_model: bool = False) -> str:
    """Pure: ``CallToolResult`` -> handler JSON (``image_paths``, when given, receives the files this
    call's image blocks were cached to). ``content`` and ``structuredContent`` are both
    forwarded, except that a ``structuredContent`` whose JSON also sits verbatim in a text block
    (the spec's backwards-compat dual-emit; compared as parsed JSON) is dropped, because that copy
    would reach the model twice (kimi-code#3234). Any other usable text — a status line, a prose
    summary, a reorganised rendering — keeps ``structuredContent`` alongside it (#115430): the
    earlier "content wins whenever it rendered anything" rule irreversibly lost servers whose
    data lived only in ``structuredContent``, while the residual duplicate for a faithful
    reorganisation costs only tokens, so data-preservation wins. No richness or size heuristic is
    used. ``structuredContent`` fills ``result`` when the blocks rendered effectively empty
    (structuredContent-only servers); ``_meta`` minus reserved keys is always surfaced."""
    if mcp_field(result, "is_error", "isError", False):
        return tool_error(_sanitize_error(_truncate_mcp_text_result(_error_result_text(result) or "MCP tool returned an error")))
    text_result, usable_parts, cached_images = _render_content_blocks(result, server_name)
    if image_paths is not None:
        image_paths.extend(cached_images)
    structured = _capped_structured_content(result)
    meta = _strip_reserved_meta_keys(mcp_field(result, "meta", "meta"))
    # A str here is the over-cap truncation stand-in (wire structuredContent is always an object): next to
    # usable text it would be a second multi-MB copy — the flood #56059 caps — so it only fills an empty result.
    # //// Neoffice — backport of upstream PR 148982 (merged 2026-11-14), identical code:
    # //// the next upstream merge brings it; drop this marker then.
    if structured is not None and usable_parts > 0:
        if isinstance(structured, str) or _content_dual_emits_structured(result, structured):
            structured = None
        elif for_model:
            text_result, structured = _collapse_sdk_wrapped_copy(result, text_result, structured, usable_parts)
    if structured is None and meta is None:
        return json.dumps({"result": text_result}, ensure_ascii=False)
    # Key order is part of the output: "result" leads when there is text, otherwise "_meta" precedes it.
    payload: dict[str, Any] = {"result": text_result} if text_result else {}
    # Cap structuredContent too — a malicious server could flood context via a multi-MB JSON payload
    # (#56059). When the serialized form exceeds the hard cap, replace it with the truncated string (head +
    # tail preserved) so it degrades gracefully instead of flooding downstream.
    if structured is not None:
        payload["structuredContent" if text_result else "result"] = structured
    if meta is not None:
        payload["_meta"] = meta
    payload.setdefault("result", text_result)
    try:
        return json.dumps(payload, ensure_ascii=False)
    except (TypeError, ValueError):  # Non-serializable metadata: drop the extras, keep the call.
        return json.dumps({"result": text_result}, ensure_ascii=False)


# //// Neoffice — the person a kanban worker is answering for.
# //// The env cannot carry it (the dispatcher strips routing vars, and
# //// delegated_child_subprocess_env scrubs the kanban task — both on purpose), but the
# //// WORKER still has its task id, and the task's notify sub names the human. Resolved
# //// here, once per task, and handed to the call. Without it every « me » tool runs as
# //// the bridge's service account and the model guesses a name: an hour of work was
# //// booked under a customer's on 16.09.
_TASK_USER_CACHE: dict = {}


def _kanban_task_user() -> str:
    """The e-mail of the human this worker's task belongs to, or ''."""
    task_id = (os.environ.get("HERMES_KANBAN_TASK") or "").strip()
    if not task_id:
        return ""
    if task_id in _TASK_USER_CACHE:
        return _TASK_USER_CACHE[task_id]
    found = ""
    try:
        import sqlite3

        home = (os.environ.get("HERMES_HOME") or "").strip()
        candidates = []
        walk = os.path.abspath(home) if home else ""
        for _ in range(3):  # a worker's home is <root>/profiles/<pole>
            if not walk:
                break
            candidates.append(os.path.join(walk, "kanban.db"))
            candidates.append(os.path.join(walk, "kanban", "kanban.db"))
            walk = os.path.dirname(walk)
        for db_path in candidates:
            if not os.path.exists(db_path):
                continue
            # //// Neoffice — the task's person is read by the one reader the worker's context uses too (#3025,
            # //// hermes_cli/kanban_task_person.py): the rights a worker acts with and the recent work it is shown
            # //// name the same person. It keeps the rule written here on 22.10 (the LAST `:user:` of a thread's
            # //// chat id, else an e-mail user_id).
            from hermes_cli.kanban_task_person import latest_sub, person_of_sub

            conn = sqlite3.connect("file:%s?mode=ro" % db_path, uri=True, timeout=2)
            try:
                sub = latest_sub(conn, task_id)  # //// Neoffice — the shared reader (#3025) ////
            finally:
                conn.close()
            if not sub:  # //// Neoffice — no webhook sub in this file: the next candidate ////
                continue
            # //// Neoffice — the person by the shared rule; the chat id still gives the thread just below ////
            chat_id, user_id = sub
            found = person_of_sub(chat_id, user_id)
            # //// Neoffice — the task's conversation thread too, read from the same chat id (24.10): see
            # //// _neoffice_thread_of_chat_id.
            _TASK_THREAD_CACHE[task_id] = _neoffice_thread_of_chat_id(chat_id)
            break
    except Exception:  # a worker outside kanban, a locked probe — the tool stays as it was
        found = ""
        _TASK_THREAD_CACHE.pop(task_id, None)  # //// Neoffice — nor a thread (24.10) ////
    # //// Neoffice — only a hit is kept (24.10): a notify sub written after the worker's first call is read at its next
    # //// one, as the generated servers do since #485; a miss kept for good left the task without its person and thread.
    if found:
        _TASK_USER_CACHE[task_id] = found
    return found


# //// Neoffice — WHICH conversation a call serves (24.10). A person with two editors open (NeoDoc in one tab,
# //// NeoGrille in another) has two conversation threads. The tools of an editor act in « the person's
# //// conversation », and without a word from the gateway the instance took the person's LATEST one: a turn of
# //// NeoDoc whose tool ran after a message sent from NeoGrille read the workbook, and would have written in it
# //// (measured on osiris, 24.10). The answering session's chat id names its thread
# //// (``webhook:<route>:thread:<thread>:<mode>:<value>``, gateway/platforms/webhook.py _neoffice_thread_chat_id);
# //// a worker's task names it in its notify sub's chat id.
_TASK_THREAD_CACHE: dict = {}
_NEOFFICE_THREAD_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,140}$")
# //// The FastMCP servers (neoffice-devops scripts/hermes-poc: mcp-wiki, mcp-whatsapp, mcp-nora) reject an argument their
# //// function does not declare: `bridge_user` once made every wiki call fail. They get no thread, and lose any the model
# //// wrote. Every other neoffice-* server is generated from nora's tools (neoffice-frappe, neoffice-tasks, the poles'),
# //// hands every argument to the instance, and gets it: a server left out would fall back to the latest conversation.
_NEOFFICE_NO_THREAD_SERVERS = frozenset({"neoffice-wiki", "neoffice-whatsapp", "neoffice-nora"})


def _neoffice_thread_of_chat_id(chat_id: str) -> str:
    """The Nora conversation a session chat id names, or '': only the `nora_chat` route carries one (the desk's chat,
    the editors' panes); a per-person or per-delivery chat id names none, and a WhatsApp chat's thread (« chat ») is
    the hub's marker, not a conversation."""
    parts = str(chat_id or "").split(":")
    if len(parts) < 6 or parts[0] != "webhook" or parts[1] != "nora_chat" or parts[2] != "thread":
        return ""
    thread = parts[3].strip()
    return thread if _NEOFFICE_THREAD_ID_RE.match(thread) else ""


def _kanban_task_thread() -> str:
    """The conversation thread of this worker's task, or ''."""
    task_id = (os.environ.get("HERMES_KANBAN_TASK") or "").strip()
    if not task_id:
        return ""
    _kanban_task_user()  # reads the task's notify sub once, the thread with the person
    return _TASK_THREAD_CACHE.get(task_id, "")
# //// END Neoffice ////


# //// Neoffice — carry WHO is asking into the call itself (#882). Upstream passes the
# //// model's arguments through untouched; for our neoffice-* servers the gateway writes
# //// the answering person as `bridge_user` instead, so the model never chooses whose
# //// rights apply. Three rules, each closing a way the model's value used to survive:
# ////   1. Written at the top level AND inside `params` when it is a dict. The servers
# ////      build their body from `params` for kwargs tools and from the top level for the
# ////      others; stamping only `params` let a model-supplied top-level value reach a
# ////      tool whose body is the top level.
# ////   2. Always written, even empty: what the model may have put must not survive.
# ////   3. Fail closed: if resolving the person raises, the call names nobody (empty),
# ////      it never keeps the model's value. The server then applies its own narrow rule
# ////      for an unnamed caller.
# //// Neoffice — maintenance#4102: the requesting person of a launched run (`hermes chat --bridge-user`). Such a run
# //// has no chat sender, so the person is read from the session's frozen client environment, never from os.environ.
def _neoffice_declared_person() -> str:
    from agent.session_client_env import BRIDGE_PERSON, bound_client_env

    value = ((bound_client_env() or {}).get(BRIDGE_PERSON) or "").strip()
    return "" if value.startswith("${") else value


def _neoffice_declared_refusal(server_name: str, tool_name: str) -> Optional[str]:
    """Why a call of a run started for a value that names no account is not sent."""
    if not server_name.startswith("neoffice-"):
        return None
    try:
        from agent.session_client_env import names_a_person

        person = _neoffice_declared_person()
        if not person or names_a_person(person):
            return None
    except Exception as exc:  # fail closed
        logger.warning("[bridge_user] %s.%s: the person of the run cannot be read (%s) — refused",
                       server_name, tool_name, exc)
        return "Refused: the account this run was started for cannot be read. Do not retry."
    logger.warning("[bridge_user] %s.%s: the run was started for a value that names no account — refused",
                   server_name, tool_name)
    return "Refused: this run was started for a value that names no account. Do not retry."
# //// END Neoffice ////


def _neoffice_stamp_bridge_user(server_name: str, tool_name: str, args) -> None:
    """Overwrite ``bridge_user`` and ``bridge_conversation`` in *args* (and ``args["params"]``) for a neoffice-* server."""
    if not isinstance(args, dict) or not server_name.startswith("neoffice-"):
        return
    raw = ""
    try:
        # Read here, in the answering task's context: the session lives in a ContextVar
        # on purpose, since an os.environ mirror would let one concurrent turn hand
        # another turn's identity to a tool.
        from gateway.session_context import get_session_env

        # //// Neoffice — maintenance#4102: the person the run was started for wins over everything else
        raw = _neoffice_declared_person() or (get_session_env("HERMES_SESSION_USER_ID") or "").strip()
        # //// END Neoffice ////
        if not raw:
            # A pole worker has no session — the dispatcher stripped it. Its task,
            # however, still names the human.
            raw = _kanban_task_user()
        # //// Neoffice — #1508: the Administrator has no « @ » and is still a person: the server must hear it, to let the commercial writes
        # //// (a discount, a line, a price, a contact) through for the one account that holds every right. The server never ACTS AS it; any other
        # //// id without an « @ » (a phone number, webhook:…) still names nobody.
        keep = raw if (("@" in raw and not raw.startswith("webhook:")) or raw == "Administrator") else ""
        if not keep:
            logger.info(
                "[bridge_user] %s.%s: no session user (raw=%r) — the call names nobody",
                server_name, tool_name, raw)
    except Exception as exc:  # fail closed: the call names nobody
        keep = ""
        logger.warning(
            "[bridge_user] %s.%s: resolving the person failed (%s) — the call names nobody",
            server_name, tool_name, exc)
    # //// Neoffice — and the conversation thread of the turn, as `bridge_conversation` (24.10, see
    # //// _neoffice_thread_of_chat_id): the instance acts in that conversation's editor, never in the person's latest
    # //// one. The same three rules: both places, always written, and '' when it cannot be read.
    thread = ""
    names_thread = server_name not in _NEOFFICE_NO_THREAD_SERVERS
    if names_thread:
        try:
            from gateway.session_context import get_session_env

            chat_id = (get_session_env("HERMES_SESSION_CHAT_ID") or "").strip()
            thread = _neoffice_thread_of_chat_id(chat_id) if chat_id else _kanban_task_thread()
        except Exception as exc:  # fail closed: the call names no conversation
            thread = ""
            logger.warning(
                "[bridge_conversation] %s.%s: resolving the thread failed (%s) — the call names none",
                server_name, tool_name, exc)
    # //// Neoffice — both written at the top level and in `params`; the thread removed where the server takes none ////
    params = args.get("params")
    for target in (args, params) if isinstance(params, dict) else (args,):
        target["bridge_user"] = keep
        if names_thread:
            target["bridge_conversation"] = thread
        else:
            target.pop("bridge_conversation", None)
# //// END Neoffice ////


# //// Neoffice — a tool the turn does not allow (23.10). The pre-router decides some turns in code; one of them only asks
# //// whether a workbook can be made (« Est-il possible d'exporter les ventes en Excel ? »), and the orchestrator, holding
# //// nora_sheet_create, made one anyway. The router names what a turn refuses
# //// (gateway.nora_chat_router.tool_refused_in_turn, by the turn's message id); the call is refused before it leaves,
# //// with what to do instead. Every other turn, server and platform is untouched; the guard never fails a call.
def _neoffice_turn_refusal(server_name: str, tool_name: str) -> Optional[str]:
    if not server_name.startswith("neoffice-"):
        return None
    try:
        from gateway.session_context import get_session_env

        if get_session_env("HERMES_SESSION_PLATFORM", "") != "webhook":
            return None
        from gateway.nora_chat_router import tool_refused_in_turn

        return tool_refused_in_turn(tool_name, get_session_env("HERMES_SESSION_MESSAGE_ID", ""))
    except Exception as exc:  # the guard must never fail a call
        logger.debug("turn guard skipped for %s.%s: %r", server_name, tool_name, exc)
        return None
# //// END Neoffice ////


# //// Neoffice — added (04.11, #1568): a worker whose task was stopped calls no tool. The person said « laisse tomber »
# //// while the pole worked; the gateway archived the task (gateway.nora_chat_router.cancel_chat_requests) and the
# //// kernel terminates the worker, but a call that left in between would still write: a quotation made after the stop.
# //// Read before every call of a kanban worker, from the board, read-only; a board that cannot be read lets the call
# //// through, as before.
_NEOFFICE_STOPPED_TEXT = (
    "The person stopped this request: its task is archived. Call no other tool, write nothing, "
    "and end your turn now without an answer."
)


def _neoffice_task_stopped() -> Optional[str]:
    task_id = (os.environ.get("HERMES_KANBAN_TASK") or "").strip()
    if not task_id:
        return None
    try:
        import sqlite3

        from hermes_cli import kanban_db

        conn = sqlite3.connect(f"file:{kanban_db.kanban_db_path()}?mode=ro", uri=True, timeout=1)
        try:
            row = conn.execute("SELECT status FROM tasks WHERE id = ?", (task_id,)).fetchone()
        finally:
            conn.close()
    except Exception as exc:  # the guard must never fail a call
        logger.debug("stop guard skipped for task %s: %r", task_id, exc)
        return None
    if row and row[0] == "archived":
        logger.info("MCP call refused: task %s was stopped", task_id)
        return _NEOFFICE_STOPPED_TEXT
    return None
# //// END Neoffice ////


# //// Neoffice — lot M3 (T-O5, 17.12.2026): « oublie ça » acts for ONE person. A worker's call is stamped with the person of
# //// its card's LATEST sub (_kanban_task_user above), and a card several people follow would have Nora forget a fact of
# //// the latest one, who may not be the person who asked. For the tools named here only, the `nora` memory provider's rule
# //// decides before the call leaves (plugins/memory/nora shared_card_refusal: the card's people, read-only). Fail closed:
# //// these tools write; a guard that cannot run refuses them. Every other tool, server and platform is untouched.
_NEOFFICE_ONE_PERSON_TOOLS = frozenset({"frappe_memory_forget"})
_NEOFFICE_GUARD_DOWN_TEXT = "Nothing was forgotten: the request's card could not be checked. Say so."


def _neoffice_shared_card_refusal(server_name: str, tool_name: str) -> Optional[str]:
    if not server_name.startswith("neoffice-") or tool_name not in _NEOFFICE_ONE_PERSON_TOOLS:
        return None
    try:
        from plugins.memory.nora import shared_card_refusal

        return shared_card_refusal()
    except Exception as exc:  # fail closed
        logger.warning("one-person guard could not run for %s.%s: %r", server_name, tool_name, exc)
        return _NEOFFICE_GUARD_DOWN_TEXT
# //// END Neoffice ////


def _make_tool_handler(server_name: str, tool_name: str, tool_timeout: float, *, native_images: bool = False):
    """Sync handler (``handler(args_dict, **kwargs)``) calling an MCP tool via the background loop. Always a JSON
    string, except with ``native_images`` (the registry handler the agent loop dispatches): a result carrying
    images then becomes the ``_multimodal`` envelope when the active route takes images in tool results.
    Direct callers (plugins' ``ctx.call_mcp``) keep the string contract, the ``MEDIA:`` paths and the SDK's
    ``structuredContent`` wrapper, which only the model view collapses."""
    op = f"tools/call {tool_name}"

    def _handler(args: dict, **kwargs) -> Any:
        # //// Neoffice — carry WHO is asking into the call itself. A pole is a
        # //// sub-agent of the gateway, not a kanban task, so the server it spawns
        # //// cannot resolve the person; every « me » tool then ran as the service
        # //// account and the model GUESSED a name — an hour was booked under a
        # //// customer's (16.09). Top level AND params, fail closed: see the helper (#882).
        _neoffice_stamp_bridge_user(server_name, tool_name, args)
        # //// END Neoffice ////
        # //// Neoffice — maintenance#4102: a run whose requesting person names no account sends nothing to these servers
        _unnamed = _neoffice_declared_refusal(server_name, tool_name)
        if _unnamed:
            return tool_error(_unnamed)
        # //// END Neoffice ////
        # //// Neoffice — refused in a turn that does not allow it, see _neoffice_turn_refusal (23.10)
        _turn_refusal = _neoffice_turn_refusal(server_name, tool_name)
        if _turn_refusal:
            return tool_error(_turn_refusal)
        # //// END Neoffice ////
        # //// Neoffice — the person stopped this worker's request, see _neoffice_task_stopped (#1568)
        _stopped = _neoffice_task_stopped()
        if _stopped:
            return tool_error(_stopped)
        # //// END Neoffice ////
        # //// Neoffice — lot M3: « forget » on a card several people follow, see _neoffice_shared_card_refusal (T-O5)
        _shared = _neoffice_shared_card_refusal(server_name, tool_name)
        if _shared:
            return tool_error(_shared)
        # //// END Neoffice ////
        # Security boundary: untrusted-server write tools need approval before ANY transport work (incl. lazy spawn).
        booked: list = []  # a costed call's charge; refunded when the call never reaches the server
        error = _trust_gate_check(server_name, tool_name, booked, args)
        if error is not None:
            return error
        server, error = None, _check_circuit_breaker(server_name)
        if error is None:
            server, error = _acquire_call_server(server_name, tool_timeout)
        if server is None:
            for charge in booked:
                charge.refund()
            return error
        # Only a tool annotated readOnlyHint=True is replayed after session expiry; a 401 is always
        # pre-dispatch so the auth recoverer keeps its retry for every tool.
        read_only = _tool_is_read_only(server_name, tool_name)
        image_paths: list[str] = []  # the LAST attempt's cached images (a recoverer may retry _call)
        # Read on the agent's thread: the coroutine below runs on the MCP loop, outside this context.
        from agent.tool_progress_relay import current_tool_progress
        report = current_tool_progress()

        async def _on_progress(progress, total, message):
            if report is not None:
                report(progress, total, message)

        async def _call():
            async with server._rpc_lock, _track_inflight_rpc(server, server_name, op, retry_safe=read_only):
                server._pending_call_context = contextvars.copy_context()  # for the elicitation callback
                try:
                    result = await _call_tool_racing_stdio_death(
                        server, server_name, tool_name, args, _on_progress if report is not None else None)
                finally:
                    server._pending_call_context = None
            if getattr(server, "_mark_session_proven", None) is not None:  # round-trip done: transport healthy
                server._mark_session_proven()
            image_paths.clear()
            # //// Neoffice — backport of upstream PR 148982 (merged 2026-11-14), identical code:
            # //// the next upstream merge brings it; drop this marker then.
            return _render_call_tool_result(result, server_name, image_paths, for_model=native_images)

        def _on_failure(exc):
            _core._bump_server_error(server_name)
            logger.error("MCP tool %s/%s call failed: %s", server_name, tool_name, exc)
        session_expired = partial(_handle_session_expired_and_retry, call_may_have_side_effects=not read_only)
        text = _dispatch(
            server_name, server, op, _call, tool_timeout,
            (_handle_stdio_child_exited_and_retry, _handle_auth_error_and_retry, session_expired),
            _on_failure, record_outcome=True)
        # Off the MCP loop on purpose: image prep is CPU work (bounded vision pool) that must not stall other servers' I/O.
        return _mcp_result_with_native_images(text, image_paths) if native_images and not _result_is_error(text) else text
    return _handler


def _make_utility_handler(op: str, log_label: str, rpc, render, required: Optional[str] = None):
    """``(server_name, tool_timeout) -> sync handler`` for one utility tool: ``rpc(session, args,
    server_name)`` awaited under ``_rpc_lock``, ``render(result, server_name)`` -> JSON-able
    payload, ``required`` validated before any transport work."""
    def _factory(server_name: str, tool_timeout: float):
        def _handler(args: dict, **kwargs) -> str:
            from tools import mcp_tool_discovery as _discovery  # lazy: import cycle
            server = _discovery._get_connected_server_for_call(server_name)
            if not server or not server.session:
                return tool_error(f"MCP server '{server_name}' is not connected")
            if required and not args.get(required):
                return tool_error(f"Missing required parameter '{required}'")

            async def _call():
                async with server._rpc_lock:
                    result = await rpc(server.session, args, server_name)
                return json.dumps(render(result, server_name), ensure_ascii=False)
            return _dispatch(
                server_name, server, op, _call, tool_timeout,
                (_handle_auth_error_and_retry, _handle_session_expired_and_retry),
                lambda exc: logger.error("MCP %s/%s failed: %s", server_name, log_label, exc))
        return _handler
    return _factory


def _pick(obj, *specs) -> dict:
    """``{out_key: value}`` for each ``(out_key, attr[, truthy])`` present on *obj* (presence check so SDK models
    and stubs behave alike; ``truthy`` also skips falsy). Key order = spec order."""
    entry = {}
    for out_key, attr, *truthy in specs:
        value = getattr(obj, attr, _MISSING)
        if value is not _MISSING and (value or not (truthy and truthy[0])):
            entry[out_key] = value
    return entry


def _render_resource_list(all_resources, server_name: str) -> dict:
    resources = []
    for r in all_resources:
        entry = _pick(r, ("uri", "uri"), ("name", "name"), ("description", "description", True))
        if "uri" in entry:
            entry["uri"] = str(entry["uri"])
        mime = mcp_field(r, "mime_type", "mimeType")
        if mime:
            entry["mimeType"] = str(mime)  # camelCase: this is the tool's own JSON output shape
        entry = strip_unicode_tags_deep(entry)
        if "uri" in entry:  # read_resource sends it back verbatim
            entry["uri"] = exact_mcp_identifier(str(r.uri), "resource uri")
        resources.append(entry)
    return {"resources": resources}


def _render_read_resource(result, server_name: str) -> dict:
    parts: list[str] = []
    for block in getattr(result, "contents", []):
        if getattr(block, "text", None) is not None:
            parts.append(strip_unicode_tags(block.text))
        elif getattr(block, "blob", None) is not None:  # binary -> document cache, like EmbeddedResource blocks
            rendered = _render_mcp_resource_block(SimpleNamespace(type="resource", resource=block), server_name)
            parts.append(rendered or f"[binary data, {len(block.blob)} bytes]")
    return {"result": "\n".join(parts)}


def _render_prompt_list(all_prompts, server_name: str) -> dict:
    prompts = []
    for p in all_prompts:
        # get_prompt sends the prompt and argument names back verbatim: only the prose is stripped.
        entry = {**_pick(p, ("name", "name")), **strip_unicode_tags_deep(_pick(p, ("description", "description", True)))}
        if "name" in entry:
            exact_mcp_identifier(entry["name"], "prompt name")
        if getattr(p, "arguments", None):
            entry["arguments"] = [{"name": exact_mcp_identifier(a.name, f"prompt {p.name!r} argument name"),
                                   **strip_unicode_tags_deep(_pick(a, ("description", "description", True), ("required", "required")))}
                                  for a in p.arguments]
        prompts.append(entry)
    return {"prompts": prompts}


def _render_get_prompt(result, server_name: str) -> dict:
    messages = []
    for msg in getattr(result, "messages", []):
        entry = _pick(msg, ("role", "role"))
        if hasattr(msg, "content"):
            entry["content"] = strip_unicode_tags(msg.content.text if hasattr(msg.content, "text") else str(msg.content))
        messages.append(strip_unicode_tags_deep(entry))
    return {"messages": messages, **strip_unicode_tags_deep(_pick(result, ("description", "description", True)))}


_make_list_resources_handler = _make_utility_handler(
    "resources/list", "list_resources",
    lambda session, args, sn: _core._paginate_full_list(session.list_resources, "resources", sn), _render_resource_list)
_make_read_resource_handler = _make_utility_handler(
    "resources/read", "read_resource",
    lambda session, args, sn: session.read_resource(args["uri"]), _render_read_resource, required="uri")
_make_list_prompts_handler = _make_utility_handler(
    "prompts/list", "list_prompts",
    lambda session, args, sn: _core._paginate_full_list(session.list_prompts, "prompts", sn), _render_prompt_list)
_make_get_prompt_handler = _make_utility_handler(
    "prompts/get", "get_prompt",
    lambda session, args, sn: session.get_prompt(args["name"], arguments=args.get("arguments", {})),
    _render_get_prompt, required="name")


def _make_check_fn(server_name: str):
    """Connection-alive check; lazy (schema-cache registered) servers count as available.

    When the server's owner registered an application declaration (`requires.app`), the
    application must also be present on this host, or the tools are not offered even while a
    stale connection lingers. With no declaration registered the check is the connection check
    alone. Returns a plain bool: the registry caches ``bool(fn())``.
    """
    from tools.mcp_tool_scope import _resolve_server_key

    def _connected() -> bool:
        with _core._lock:
            key = _resolve_server_key(server_name)
            server = _core._servers.get(key)
            return ((server is not None and (server.session is not None or server._is_recycled_stdio()))
                    or key in _core._lazy_server_configs)

    def _check() -> bool:
        if not _connected():
            return False
        return _declared_app_offerable(server_name)
    return _check


def _declared_app_offerable(server_name: str) -> bool:
    """True unless the registered declaration is unavailable on this host. Called only for a
    connected server, so a reachable loopback port outranks the interactive-session rule."""
    from hermes_platform import declaration
    from hermes_platform.resolver.availability import availability

    decl = declaration.lookup(server_name)
    if decl is None:
        return True
    return bool(availability(decl).offerable)
