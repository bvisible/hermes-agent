"""Generic webhook platform adapter: aiohttp server that validates HMAC-signed POSTs (GitHub, GitLab,
Svix, Linear, generic), renders payloads into agent prompts, and routes responses back (github_comment
or any gateway platform). Routes live under platforms.webhook.extra.routes: events (header filter),
secret (REQUIRED; "INSECURE_NO_AUTH" skips validation, loopback only), prompt template, skills,
deliver/deliver_extra, deliver_only (rendered prompt IS the message), cron_job (fire an existing cron
job per event; the rendered prompt is transient per-run context; exclusive with deliver_only), mirror_to_session
(opt-in: a delivered response is also written into the target chat's transcript so follow-ups there have
context). Per-route rate limiting,
idempotency cache, body-size caps checked before reading. Generic HMAC V2 binds a timestamp for
replay protection; body-only V1 is deprecated but accepted with a warning."""

import asyncio
import base64
import binascii
import hashlib
import hmac
import json
import logging
import os
import re
import subprocess
import time
import uuid
from collections import deque
from datetime import datetime, timezone, UTC
from contextlib import nullcontext, suppress
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional
from urllib.parse import urlsplit  # //// Neoffice — _neoffice_bench_router

try:
    from aiohttp import web

    AIOHTTP_AVAILABLE = True
except ImportError:
    AIOHTTP_AVAILABLE = False
    web = None  # type: ignore[assignment]

from gateway.config import Platform, PlatformConfig
# //// Neoffice — shared with the persisted-transcript path; see neoffice_branding.py.
from neoffice_branding import strip_internal_mechanics
# //// END Neoffice ////
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent, MessageType
from gateway.platforms.tcp_site import start_tcp_site
from gateway.platforms.webhook_coalesce import WebhookCoalescer, validate_coalesce_config
from gateway.neoffice_scope import with_launch_profile_secrets  # //// Neoffice — memory webhooks, outside any turn
from gateway.platforms.webhook_filters import DEFAULT_SCRIPT_TIMEOUT_SECONDS, WebhookRouteProcessor
from gateway.platforms.webhook_mcp_events import (
    handle_mcp_event_control, mcp_event_delivery_id, render_mcp_event_prompt)
from gateway.response_filters import is_autonomous_silence_response

logger = logging.getLogger(__name__)

# _resolve_request_profile sentinel: /p/<profile>/ names a profile this gateway does not serve (→ 404);
# distinct from None (no prefix / default).
_PROFILE_REJECTED = object()
_UNPARSEABLE = object()

_BUILTIN_DELIVER_PLATFORMS = {
    "telegram", "discord", "slack", "signal", "sms", "whatsapp", "matrix", "mattermost",
    "email", "dingtalk", "feishu", "wecom", "wecom_callback", "weixin",
    "bluebubbles", "qqbot"}

# ``None`` → aiohttp binds BOTH address families. "0.0.0.0" is IPv4-only (unreachable on IPv6-only
# networks such as Fly.io 6PN); "::" becomes IPv6-only where the kernel sets IPV6_V6ONLY=1, breaking
# the 127.0.0.1 health check. Users can pin a host via ``platforms.webhook.extra.host``.
DEFAULT_HOST = None
DEFAULT_PORT = 8644
_INSECURE_NO_AUTH = "INSECURE_NO_AUTH"
_DYNAMIC_ROUTES_FILENAME = "webhook_subscriptions.json"
_RATE_WINDOW_SECONDS = 60.0
# Hosts that only serve same-machine connections; anything else is a public bind.
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "ip6-localhost", "ip6-loopback"})
_V2_REPLAY_WINDOW_SECONDS = 300
_TEMPLATE_KEY_RE = re.compile(r"\{([a-zA-Z0-9_.]+)\}")
_REPO_RE = re.compile(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+")
# Credentials `gh` reads; a routed profile's github_comment must use its own, never the process env's.
_GH_TOKEN_VARS = ("GH_TOKEN", "GITHUB_TOKEN")


def _header_delivery_id(headers) -> str:
    """The provider's delivery id (GitHub, Svix, Standard Webhooks, generic), else a fresh one."""
    return headers.get("X-GitHub-Delivery", headers.get("svix-id", headers.get(
        "webhook-id", headers.get("X-Request-ID", uuid.uuid4().hex))))


@dataclass(frozen=True)
class _WebhookDeliveryIdentity:
    """Collision-free identity for one provider delivery on one routed webhook route."""

    profile: str
    route: str
    delivery_id: str

    @classmethod
    def from_parts(cls, profile: Optional[str], route: str, delivery_id: str) -> "_WebhookDeliveryIdentity":
        return cls(profile=profile or "default", route=route, delivery_id=delivery_id)

    @property
    def session_chat_id(self) -> str:
        # A versioned canonical JSON tuple avoids delimiter ambiguity while keeping the chat id safe
        # for session-key persistence even when provider-controlled fields contain ':' or '/'.
        payload = json.dumps(
            (self.profile, self.route, self.delivery_id), ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
        token = base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")
        return f"webhook:v2:{token}"

    @staticmethod
    def route_from_chat_id(chat_id: str) -> str:
        """The route a delivery chat id names: decoded from a ``webhook:v2:`` token, else the legacy
        ``webhook:{route}:{delivery}`` spelling that admissions queued before the upgrade still carry."""
        prefix = "webhook:v2:"
        if chat_id.startswith(prefix):
            token = chat_id[len(prefix):]
            _profile, route, _delivery = json.loads(base64.urlsafe_b64decode(token + "=" * (-len(token) % 4)))
            return str(route)
        return chat_id.split(":", 2)[1]


def _is_loopback_host(host: Optional[str]) -> bool:
    """True when `host` binds only to the local machine (falsy → non-loopback: usually a public default bind)."""
    return bool(host) and host.strip().lower() in _LOOPBACK_HOSTS


def _hmac_str_equal(provided: str, expected: str) -> bool:
    """Timing-safe str equality tolerant of non-ASCII: ``compare_digest`` raises TypeError on non-ASCII
    str and ``provided`` is an attacker-controlled header, so compare as UTF-8 bytes to fail closed."""
    return hmac.compare_digest(provided.encode(), expected.encode())


def _hex_hmac(secret: str, data: bytes) -> str:
    return hmac.new(secret.encode(), data, hashlib.sha256).hexdigest()


def _is_usable_secret(secret: object) -> bool:
    """True when ``secret`` is a string with at least one non-space character.

    A whitespace-only value is what an unset key looks like in config. It is
    falsy to a person and truthy to ``if not secret``, so a bare falsy check
    lets it through. Non-strings are rejected for the same reason.
    """
    return isinstance(secret, str) and bool(secret.strip())


def _timestamp_fresh(raw: str, stale_msg: str, *args) -> bool:
    """True when integer timestamp header *raw* is within the replay window; unparseable → False,
    stale → warn ``stale_msg % args`` and False."""
    try:
        age = abs(int(time.time()) - int(raw))
    except (TypeError, ValueError):
        return False
    if age > _V2_REPLAY_WINDOW_SECONDS:
        logger.warning(stale_msg, *args)
        return False
    return True


def _is_known_platform(name: str) -> bool:
    """Cross-platform delivery target: built-in names or plugin-registered platforms."""
    if name in _BUILTIN_DELIVER_PLATFORMS:
        return True
    with suppress(Exception):
        from gateway.platform_registry import platform_registry
        return platform_registry.is_registered(name)
    return False


def _json_error(message: str, status: int) -> web.Response:
    return web.json_response({"error": message}, status=status)


# //// Neoffice — kept after upstream dropped it with the per-session end it served: the quiet WhatsApp chat check
# //// (_neoffice_close_a_quiet_chat) still looks a session up by key without creating one.
def _peek_session_id(store, session_key: str):
    """Prefer the store's lock-held accessor; the private-path fallback is for older stores / test doubles."""
    if callable(peek := getattr(store, "peek_session_id", None)):
        return peek(session_key)
    if hasattr(store, "_ensure_loaded"):
        with suppress(Exception):
            store._ensure_loaded()
    entry = (getattr(store, "_entries", {}) or {}).get(session_key)
    return getattr(entry, "session_id", None) if entry else None
# //// END Neoffice ////


def check_webhook_requirements() -> bool:
    """Check if webhook adapter dependencies are available."""
    return AIOHTTP_AVAILABLE


def _validate_svix_signature(body: bytes, secret: str, msg_id: str, timestamp: str, signature_header: str) -> bool:
    """Svix-compatible signatures (AgentMail): base64 HMAC-SHA256 of "{id}.{timestamp}.{body}"."""
    if not (msg_id and timestamp and signature_header and secret):
        return False
    if not _timestamp_fresh(timestamp, "[webhook] Svix signature timestamp outside replay window"):
        return False
    if secret.startswith("whsec_"):
        try:
            key = base64.b64decode(secret.removeprefix("whsec_"), validate=True)
        except (binascii.Error, ValueError):
            logger.debug("[webhook] Invalid whsec_ Svix signing secret")
            return False
        # "whsec_" alone decodes to b"": a public HMAC key, same as a blank secret. HMAC zero-pads the
        # key, so an all-NUL key signs exactly like b"" and is refused with it.
        if not key.strip(b"\x00 \t\r\n\x0b\x0c"):
            return False
    else:
        # Some providers document Svix-style headers but hand out raw shared secrets.
        logger.debug("[webhook] Validating Svix-style signature with raw secret")
        key = secret.encode()
    signed_content = msg_id.encode() + b"." + timestamp.encode() + b"." + body
    expected = base64.b64encode(hmac.new(key, signed_content, hashlib.sha256).digest()).decode()
    # Multiple space-separated "vN,<base64>" entries during secret rotation.
    for part in signature_header.split():
        version, _, signature = part.partition(",")
        if _ and version == "v1" and _hmac_str_equal(signature, expected):
            return True
    return False


# //// Neoffice — added function (no upstream equivalent, 20.09). See its call site in
# //// the route handler for why it exists and why it has been lost twice.
_NEOFFICE_MONTHS_FR = (
    "janvier", "février", "mars", "avril", "mai", "juin",
    "juillet", "août", "septembre", "octobre", "novembre", "décembre",
)
_NEOFFICE_DAYS_FR = (
    "lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche",
)
# Not strftime("%A"): that follows the process locale, which is C on a server — it
# would read "Monday" here and something else on a host with a locale configured.
_NEOFFICE_DAYS_EN = (
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
)


def _neoffice_inject_datetime_tokens(payload: dict, now=None) -> dict:
    """Fill ``{date}``, ``{time}``, ``{year}``, ``{weekday}``, ``{today_fr}`` unless set.

    WHO THIS FEEDS, because it is easy to mistake for dead code: the desk route is fed
    by nora, which sends its own tokens from send_chat at the SITE's clock — a better
    source, and ``setdefault`` means it wins. This exists for the WhatsApp route, whose
    payload comes from the central router and carries no clock at all.

    That route deliberately cites no date token TODAY: the fleet runs version-15, where
    this function does not exist, so a ``{date}`` written into the template now would
    reach every instance as a raw brace. It becomes live the day this branch ships —
    one line in the template, and this is already waiting for it.

    ``weekday`` is English (``Monday``) so the desk and WhatsApp templates can cite the
    same sentence; ``today_fr`` stays French for a template that speaks to the customer.

    Europe/Zurich, because the server clock is UTC and the date is what the customer
    reads: two hours behind also means the WRONG DAY between midnight and 02:00.
    Falls back to the local clock only if the zone database is unavailable, which is
    better than handing the model nothing.
    """
    if not isinstance(payload, dict):
        return payload
    if now is None:
        from datetime import datetime as _dt
        try:
            from zoneinfo import ZoneInfo

            now = _dt.now(ZoneInfo("Europe/Zurich"))
        except Exception:  # noqa: BLE001 — a missing tz database must not cost the date
            now = _dt.now()
    payload.setdefault("date", now.strftime("%Y-%m-%d"))
    payload.setdefault("time", now.strftime("%H:%M"))
    payload.setdefault("year", str(now.year))
    payload.setdefault("weekday", _NEOFFICE_DAYS_EN[now.weekday()])
    payload.setdefault(
        "today_fr",
        f"{_NEOFFICE_DAYS_FR[now.weekday()]} {now.day} "
        f"{_NEOFFICE_MONTHS_FR[now.month - 1]} {now.year}",
    )
    return payload
# //// END Neoffice ////


# //// Neoffice — the WhatsApp inbound route deduplicates on the PROVIDER's message id.
# //// Our central WhatsApp router sends no delivery header, so the delivery id falls back
# //// to this gateway's own millisecond clock: a router retry after a 5xx or a refused
# //// connection (up to 3 attempts, 4 s apart, same payload bytes) arrives with a NEW id,
# //// passes the duplicate check, and can start a second run and a second kanban task for
# //// the same message. The router forwards the provider's id (the WhatsApp message key)
# //// as `message_id`, built once outside its retry loop and omitted — never empty — when
# //// missing. When present it becomes the delivery id, so the in-memory duplicate check
# //// AND the kanban task's idempotency key recognise the retry, the latter even across a
# //// gateway restart. Route-prefixed like upstream's derived ids (open PR #33384), so it
# //// cannot collide with another route's ids. Absent or blank: unchanged behaviour.
_NEOFFICE_PROVIDER_ID_ROUTES = frozenset({"whatsapp_inbox"})


# //// Neoffice — a test's own WhatsApp router, on this machine only (25.10). The latency bench of hermes-poc
# //// (tests/llm/22) posts real messages on the whatsapp_inbox route with made-up numbers, and their replies went to
# //// the central router on the hub, which waited 15 s on WhatsApp for each one: twelve attempts per worker result,
# //// 24 timeouts in the log at every run, on the router every client's WhatsApp goes through. The route declares
# //// `bench_router_url: '{bench_router_url}'`: a payload that gives an http address of THIS machine has its replies
# //// sent there, without the central router's key. Any other value changes nothing, and a payload of the real
# //// router has no such field (the template stays literal), so its replies go where they always went.
_NEOFFICE_BENCH_ROUTER_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})


def _neoffice_bench_router(extra: dict) -> dict:
    """*extra* with its router address and key replaced by the payload's loopback bench router, if it gives one."""
    url = extra.get("bench_router_url")
    if not isinstance(url, str) or not url.startswith("http://"):
        return extra
    try:
        parsed = urlsplit(url)
        host = parsed.hostname
    except ValueError:
        return extra
    if host not in _NEOFFICE_BENCH_ROUTER_HOSTS or parsed.username or parsed.password:
        return extra
    return {**extra, "router_url": url.rstrip("/"), "router_api_key": "bench-router"}
# //// END Neoffice ////


def _neoffice_provider_delivery_id(route_name: str, payload: Any, delivery_id: str) -> str:
    """The delivery id to deduplicate on: the provider's message id on a route listed in
    _NEOFFICE_PROVIDER_ID_ROUTES when the payload carries one, else ``delivery_id``."""
    if route_name not in _NEOFFICE_PROVIDER_ID_ROUTES or not isinstance(payload, dict):
        return delivery_id
    message_id = payload.get("message_id")
    if not isinstance(message_id, str) or not message_id.strip():
        return delivery_id
    return f"{route_name}:{message_id.strip()[:128]}"
# //// END Neoffice ////


# //// Neoffice — a conversation THREAD is the agent's session (22.10). A conversational route
# //// (`session_key: user`, see _admit_agent_run) keyed the agent's session on the person alone, and
# //// upstream closes a webhook's session when its run ends (finalize_webhook since v0.22.3, written for one
# //// session per delivery): the next message found the row ended in state.db, the routing self-heal
# //// minted a new session, and every turn of the orchestrator began with history=0. From an editor's
# //// Nora panel, « J'applique le caviardage ? » then « Oui » reached an agent that had asked nothing,
# //// and it filled the PDF form a second time (osiris, 22.10). Kept per person and left open, the
# //// session would mix the person's threads instead: the desk chat and every open document. So the
# //// thread the payload names (`conversation_id`: the desk, the mobile app, Raven, the editor panels)
# //// goes into the session chat id, and that session stays open for the thread's next message
# //// (see _finalize_delivery): « Nouvelle conversation » sends a new id, hence a new session.
# //// A route keyed on the sender's PHONE (WhatsApp, 24.10) sends no conversation_id: its chat with the number
# //// is one conversation, so that chat is the thread (_NEOFFICE_CHAT_THREAD), keyed by the gateway on the
# //// number in the central router's payload (the route's token authenticates the router), never by the model. The number is in the chat id, so two numbers never
# //// share a thread; a payload that names a WhatsApp group (_neoffice_names_a_group; the central router drops
# //// groups today) gets no thread, so a group is never taken for the person's chat. Any other payload that
# //// names no thread keeps the person's session, closed after each run as before.
# //// The thread goes BEFORE the person: two readers take the person from the end of the chat id
# //// (_deliver_nora's `user`, tools/mcp_tool_handlers.py's last `:user:`). A thread id is the client's;
# //// one outside a safe alphabet (a chat id is split on ':') is replaced by its digest.
# //// A monitoring probe (`context.channel == "monitor"`) gets no thread: each probe sends a new id and
# //// never a second message, so a thread would only leave one open session per probe.
# //// A thread nobody wrote in for a day is closed (_neoffice_end_idle_thread_sessions): prune_sessions
# //// reaps closed sessions only, and coming back to that thread later starts a new session.
_NEOFFICE_THREAD_ID_RE = re.compile(r"[A-Za-z0-9_.-]{1,80}")
_NEOFFICE_THREAD_IDLE_SECONDS = 24 * 3600
_NEOFFICE_THREAD_SWEEP_LIMIT = 50  # sessions closed per sweep, so one sweep stays short
_NEOFFICE_THREAD_SWEEP_EVERY = 600.0  # seconds between two sweeps of one adapter


def _neoffice_conversation_thread(payload: Any) -> Optional[str]:
    """The conversation thread a payload names, safe inside a chat id; None when it names none or
    comes from a monitoring probe."""
    thread = payload.get("conversation_id") if isinstance(payload, dict) else None
    if not isinstance(thread, str) or not thread.strip():
        return None
    context = payload.get("context")
    if isinstance(context, dict) and context.get("channel") == "monitor":
        return None
    thread = thread.strip()
    if _NEOFFICE_THREAD_ID_RE.fullmatch(thread):
        return thread
    return "h" + hashlib.sha256(thread.encode("utf-8")).hexdigest()[:32]


# //// Neoffice — the thread of a chat keyed on the sender's number (24.10); no digit in it, so the number is
# //// the only one in the chat id.
_NEOFFICE_CHAT_THREAD = "chat"
# //// Neoffice — where a WhatsApp group's JID would ride in a payload: a group JID ends with @g.us.
_NEOFFICE_GROUP_KEYS = ("group_id", "group", "group_jid", "groupJid", "chat_jid", "remote_jid", "remoteJid", "jid",
                        "chat_id", "chatId", "from")


def _neoffice_names_a_group(payload: Any) -> bool:
    """Whether the payload says its message was written in a WhatsApp group, not in the sender's own chat."""
    if not isinstance(payload, dict):
        return False
    if payload.get("is_group") or payload.get("isGroup") or payload.get("group_id") or payload.get("group") is True:
        return True
    message_key = payload.get("key")  # Baileys' own shape: {key: {remoteJid}}
    if isinstance(message_key, dict) and str(message_key.get("remoteJid") or "").strip().lower().endswith("@g.us"):
        return True
    return any(
        isinstance(payload.get(name), str) and payload[name].strip().lower().endswith("@g.us") for name in _NEOFFICE_GROUP_KEYS
    )


def _neoffice_thread_of(session_key_mode: str, payload: Any) -> Optional[str]:
    """The thread of a conversational message: the one its payload names, else, on a route keyed on the
    sender's phone, that sender's chat; None when it has none (see the note above _NEOFFICE_THREAD_ID_RE)."""
    # //// Neoffice — the thread a payload names wins; else, on a phone-keyed route, the sender's chat (24.10).
    thread = _neoffice_conversation_thread(payload)
    if thread or not isinstance(payload, dict) or payload.get("conversation_id"):
        return thread  # a named thread, or a probe's, which gets none
    if session_key_mode == "phone" and not _neoffice_names_a_group(payload):
        return _NEOFFICE_CHAT_THREAD
    return None


def _neoffice_thread_chat_id(route_name: str, session_key_mode: str, value: str, payload: Any) -> Optional[str]:
    """The session chat id of the thread of *payload* on a conversational route, else None."""
    thread = _neoffice_thread_of(session_key_mode, payload)
    return f"webhook:{route_name}:thread:{thread}:{session_key_mode}:{value}" if thread else None


# //// Neoffice — the thread an event's session belongs to, read from its chat id (24.10).
def _neoffice_event_thread(event: MessageEvent) -> Optional[str]:
    """The thread whose session *event* runs in (see _neoffice_thread_chat_id), else None: its chat id is
    ``webhook:<route>:thread:<thread>:<mode>:<value>`` and the thread is the one its payload gives. A
    per-delivery chat id (``webhook:v2:<base64url>``) never holds ``:thread:``."""
    # //// Neoffice — read from the chat id, then checked against the payload: the chat's thread too (24.10).
    chat_id = str(getattr(event.source, "chat_id", "") or "")
    parts = chat_id.split(":")
    if len(parts) < 6 or parts[0] != "webhook" or parts[1] == "v2" or parts[2] != "thread":
        return None
    return parts[3] if parts[3] == _neoffice_thread_of(parts[4], event.raw_message) else None


def _neoffice_is_thread_session(event: MessageEvent) -> bool:
    """Whether *event* ran in a thread's session (see _neoffice_event_thread)."""
    return _neoffice_event_thread(event) is not None


# //// Neoffice — a WhatsApp chat's thread ends after the central router's own silence (24.10, Jérémy's call): the
# //// router renews its WhatsApp thread (prior pole, film, pending question) after _CHAT_THREAD_IDLE seconds with
# //// no message from either side. An agent session kept 24 h past that let a « oui » sent hours later confirm a
# //// question the person had long forgotten, in a thread the router already saw as new. The other threads keep
# //// their 24 h: the desk and the editors show their thread on screen, and « Nouvelle conversation » ends it.
def _neoffice_chat_idle_seconds() -> float:
    """How long a WhatsApp chat's thread outlives its last message: the router's own thread idle."""
    try:
        from gateway.nora_chat_router import _CHAT_THREAD_IDLE

        return float(_CHAT_THREAD_IDLE)
    except Exception:  # the router's value cannot be read: its value of 09.10
        return 1800.0


def _neoffice_authority_db(runner: Any) -> Any:
    """The state db of the authority the gateway's launch profile belongs to (our routes run unscoped, in
    it), None when the runner has none. Since the durable queue (v0.22.3) a session's messages and its
    admissions live in the authority's db, not in a runner-wide ``_session_db``."""
    try:
        from gateway.session_authorities import active_authority

        return getattr(active_authority(runner), "db", None)
    except Exception:  # a bare runner (tests) has no authority
        return None


def _neoffice_idle_update_sql() -> str:
    """The conditional end of an idle thread session: it ends only if still open, still idle and with no
    admission queued, started or unknown, tested in the UPDATE itself, under the write lock."""
    from hermes_state_common import _sql_session_last_active

    return ("UPDATE sessions SET ended_at = ?, end_reason = ? WHERE id = ? AND ended_at IS NULL"
            f" AND (SELECT {_sql_session_last_active('s')} FROM sessions s WHERE s.id = ?) < ?"
            " AND NOT EXISTS (SELECT 1 FROM session_admissions WHERE target_session_id = ? AND status != 'terminal')")


def _neoffice_end_session_if_idle(db: Any, session_id: str, cutoff: float, update: Optional[str] = None) -> int:
    """End (``webhook_thread_idle``) *session_id* if it was last active before *cutoff*; 1 when it ended. The same
    write path as SessionDB.end_session (the end stamp and its generation bump)."""
    update = update or _neoffice_idle_update_sql()
    return db._execute_write(lambda conn: db._end_and_bump(
        conn, update, (time.time(), "webhook_thread_idle", session_id, session_id, cutoff, session_id), session_id,
        "webhook_thread_idle",
    )) or 0


def _neoffice_end_idle_thread_sessions(db: Any, cutoff: float, limit: int, busy_keys=frozenset()) -> int:
    """Close (``webhook_thread_idle``) at most *limit* open thread sessions last active before *cutoff*;
    returns how many. Last activity is the freshest of the heartbeat and the latest message. A session
    whose key has a turn in flight (*busy_keys*) is kept, and the idle test is repeated in the UPDATE
    itself, under the write lock: a message written since the SELECT keeps its session, and so does an
    admission queued since (the durable queue's own sign that a turn is pending)."""
    from hermes_state_common import _sql_session_last_active

    last_active = _sql_session_last_active("s")
    with db._read_ctx() as conn:
        rows = conn.execute(
            "SELECT s.id, s.session_key FROM sessions s WHERE s.source = 'webhook' AND s.ended_at IS NULL"
            " AND s.chat_id LIKE 'webhook:%:thread:%'"
            f" AND {last_active} < ? ORDER BY s.started_at LIMIT ?",
            (cutoff, limit),
        ).fetchall()
    # //// Neoffice — the same conditional end as a quiet WhatsApp chat's (24.10), see _neoffice_end_session_if_idle.
    update = _neoffice_idle_update_sql()
    closed = 0
    for row in rows:
        session_id, session_key = row[0], row[1]
        if session_key and session_key in busy_keys:
            continue
        # //// Neoffice — ended only if still idle, tested under the write lock.
        closed += _neoffice_end_session_if_idle(db, session_id, cutoff, update)
    return closed
# //// END Neoffice ////



# //// Neoffice — added (#625): the kind of a failure the central WhatsApp router answered.
def _whatsapp_router_error_kind(status: int, body: str) -> str:
    """not_found for a number the router cannot deliver to (a dead recipient), too_long for a
    text over its 4096-character cap, forbidden for our own credentials (every recipient fails
    alike), bad_format for another rejected request, transient otherwise."""
    text = (body or "").lower()
    if status in (404, 410) or (status == 400 and "phone" in text):
        return "not_found"
    if status == 413 or (status == 400 and "exceeds" in text):
        return "too_long"
    if status in (401, 403):
        return "forbidden"
    if status in (400, 422):
        return "bad_format"
    return "transient"
# //// END Neoffice ////

class WebhookAdapter(BasePlatformAdapter):
    """Generic webhook receiver that triggers agent runs from HTTP POSTs."""

    # Event-triggered, no human present: startup auto-resume must FINISH the interrupted work, not ask "what next?".
    # The startup auto-resume turn must instruct the model to FINISH the interrupted work instead of
    # emitting an interactive acknowledgement that abandons the task (#57056).
    interactive_resume: bool = False
    # ``/p/<profile>/webhooks/<route>`` on the shared listener (``_resolve_request_profile``).
    serves_profile_prefix: bool = True

    def __init__(self, config: PlatformConfig):
        super().__init__(config, Platform.WEBHOOK)
        extra = config.extra
        # Empty string / null host normalises to None ("bind all families").
        self._host: Optional[str] = extra.get("host", DEFAULT_HOST) or None
        self._port: int = int(extra.get("port", DEFAULT_PORT))
        self._global_secret: str = extra.get("secret", "")
        self._static_routes: dict[str, dict] = extra.get("routes", {})
        self._dynamic_routes: dict[str, dict] = {}
        self._dynamic_routes_stat: Optional[tuple] = None
        self._routes: dict[str, dict] = dict(self._static_routes)
        self._runner = None
        self._v1_signature_warned: set[str] = set()  # routes already warned about legacy V1 (once per route)
        # Keyed by session chat_id; read by EVERY send() (interim status messages AND the final
        # response) so never pop on send(). TTL-pruned on each POST.
        self._delivery_info: dict[str, dict] = {}
        self._delivery_info_created: dict[str, float] = {}
        self._delivery_info_order: deque[tuple[float, str]] = deque()
        self.gateway_runner = None  # set externally; needed for cross-platform delivery
        # Idempotency is scoped to the authenticated route and routed profile: provider delivery
        # IDs are not globally unique across unrelated webhook endpoints.
        self._seen_deliveries: dict[_WebhookDeliveryIdentity, float] = {}
        self._idempotency_ttl: int = 3600  # 1 hour
        self._seen_deliveries_next_prune_at: float = 0.0
        self._rate_counts: dict[str, deque[float]] = {}  # per-route hit timestamps in a fixed window
        self._rate_limit: int = int(extra.get("rate_limit", 30))  # per minute
        # //// Neoffice — NORA's memory events count in a bucket of their own (_handle_webhook).
        # //// The nightly pass makes up to ~40 calls per person: at the chat's 30/min it held a
        # //// long worker for half an hour. 8x the chat pace by default, `memory_rate_limit`.
        self._memory_rate_limit: int = int(extra.get("memory_rate_limit", self._rate_limit * 8))
        # //// END Neoffice ////
        self._max_body_bytes: int = int(extra.get("max_body_bytes", 1_048_576))  # 1MB
        self._script_timeout_seconds: int = int(extra.get("script_timeout_seconds", DEFAULT_SCRIPT_TIMEOUT_SECONDS))
        self._route_processor = WebhookRouteProcessor(script_timeout_seconds=self._script_timeout_seconds)
        # Opt-in per-route debounce of rapid same-entity events (route ``coalesce`` block). #92066
        self._coalescer = WebhookCoalescer(dispatch=self._spawn_agent_run, render=self._render_prompt)

    @property
    def token(self):
        # Bind native replay to the configured signing credentials. Static routes only: dynamic
        # subscriptions hot-reload on every POST, and an unrelated ``webhook subscribe`` must not
        # re-key the connector of already-admitted deliveries (their send() would see profile_mismatch).
        return json.dumps([self._global_secret, {name: route.get("secret", self._global_secret)
                           for name, route in self._static_routes.items()}], sort_keys=True)

    # --- Lifecycle ---

    def _validate_route(self, name: str, route: dict) -> None:
        """Startup validation: secret required; INSECURE_NO_AUTH only on loopback (crash early on a public footgun)."""
        secret = route.get("secret", self._global_secret)
        if not _is_usable_secret(secret):
            raise ValueError(f"[webhook] Route '{name}' HMAC secret is missing, blank, or not a string. Set 'secret' "
                             f"on the route or globally. "
                             f"For testing without auth, set secret to '{_INSECURE_NO_AUTH}'.")
        if secret == _INSECURE_NO_AUTH and not _is_loopback_host(self._host):
            raise ValueError(f"[webhook] Route '{name}' uses INSECURE_NO_AUTH secret but is bound to non-loopback "
                             f"host '{self._host}'. INSECURE_NO_AUTH is for local testing only. "
                             f"Refusing to start to prevent accidental exposure.")
        if route.get("deliver_only"):
            deliver = route.get("deliver", "log")
            if not deliver or deliver == "log":
                raise ValueError(f"[webhook] Route '{name}' has deliver_only=true but deliver is '{deliver}'. Direct "
                                 f"delivery requires a real target (telegram, discord, slack, github_comment, etc.).")
            if route.get("cron_job"):
                raise ValueError(f"[webhook] Route '{name}' sets both deliver_only and cron_job. They are mutually "
                                 f"exclusive: deliver_only pushes the rendered template as a message, cron_job fires "
                                 f"an existing cron job (which handles its own delivery).")
        validate_coalesce_config(name, route)

    async def connect(self, *, is_reconnect: bool = False) -> bool:
        self._reload_dynamic_routes()
        for name, route in self._routes.items():
            self._validate_route(name, route)
        # client_max_size enforces the cap on every read path, including chunked bodies without
        # Content-Length that bypass the header check.
        app = web.Application(client_max_size=self._max_body_bytes)
        app.router.add_get("/health", self._handle_health)
        app.router.add_post("/webhooks/{route_name}", self._handle_webhook)
        # /p/<profile>/ routes the event to that profile (honored only under gateway.multiplex_profiles).
        app.router.add_post("/p/{profile}/webhooks/{route_name}", self._handle_webhook)
        # Without an api_server listener this port is the shared listener: forward a secondary's
        # inbound-port platforms (Twilio, LINE, Teams, ...) registered in shared-listener mode.
        app.router.add_route("*", "/p/{profile}/{tail:.*}", self._handle_profile_ingress)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        try:
            await start_tcp_site(self._runner, self._host, self._port, log_tag="webhook")
        except OSError as exc:
            await self._runner.cleanup()
            self._runner = None
            logger.error("[webhook] Could not bind %s:%d: %s. Set a different host or port in config.yaml under "
                         "platforms.webhook.extra.", self._host or "all IPv4+IPv6 interfaces", self._port, exc)
            return False
        from gateway.platforms.shared_ingress import listener_base_url
        self._mark_connected(listener_base=listener_base_url(self._host, self._port))
        logger.info("[webhook] Listening on %s:%d — routes: %s", self._host or "* (all interfaces, IPv4+IPv6)",
                    self._port, ", ".join(self._routes.keys()) or "(none configured)")
        self._wire_plugin_handlers(None)
        return True

    async def disconnect(self) -> None:
        await self._coalescer.flush()  # buffered events are dispatched, not dropped, on shutdown/reconnect
        if self._runner:
            await self._runner.cleanup()
            self._runner = None
        self._mark_disconnected()
        logger.info("[webhook] Disconnected")

    async def send(self, chat_id: str, content: str, reply_to: Optional[str] = None,
                   metadata: Optional[dict[str, Any]] = None) -> SendResult:
        """Deliver the agent's response to the destination stored for its opaque ``chat_id`` —
        read with ``.get()``, never popped."""
        # Autonomous lane (no human reader): the loose marker matcher shared with cron (marker on its own
        # first/last line), because models add a sentence explaining why they stayed quiet, which the
        # interactive exact-match rule would deliver.
        if is_autonomous_silence_response(content):
            logger.info("[webhook] Response for %s is a silence marker — not delivering", chat_id)
            return SendResult(success=True)
        # //// Neoffice — delivery of NORA's customer chats (desk, WhatsApp): branding anti-leak (was tagged
        # //// "NORA CORE PATCH", the legacy alias) and the destination of a CONVERSATION. grep "//// Neoffice"
        # //// across the tree to list every divergence before an upstream rebase.
        # Branding: for the customer there is only Nora. Strip the internal vocabulary the
        # model may still emit in a reply or an ack ("le spécialiste `compta`…", "kanban").
        # Runs once, at the single delivery chokepoint. The SAME rules are applied to the
        # persisted transcript (agent/session_persistence.py) so the saved conversation and
        # the delivered one cannot disagree — hence one shared module, not two copies.
        # //// Neoffice — the customer's language rides in the delivery info (20.09).
        # //// The lookup moved ABOVE the filter for that reason only. Every replacement
        # //// sentence this filter can produce ("le service est indisponible", "je n'ai
        # //// pas reussi a aller au bout") used to be a French literal, while the pole
        # //// labels and the canned small talk next to them have spoken fr/de/it/en for
        # //// months: a German-speaking user whose turn failed read a French apology.
        # //// Absent or expired (1h TTL) falls back to French, the product default and
        # //// the behaviour before this change. The STRIPPING is language-independent,
        # //// so the persisted transcript (agent/session_persistence.py), which has no
        # //// language in scope, still removes exactly the same machinery — only the
        # //// wording of a failure sentence can differ, and only on a failed turn.
        # //// Since the durable admission (v0.22.3) the language also comes back from the retained
        # //// destination, so a reply that outlives the 1 h in-memory info keeps it.
        delivery = self._neoffice_chat_destination(chat_id, metadata)
        content = strip_internal_mechanics(content, (delivery or self._delivery_info.get(chat_id) or {}).get("language"))
        # //// END Neoffice ////
        if delivery is None:
            from gateway.platforms.webhook_delivery import retained_destination
            try:
                delivery = retained_destination(self, chat_id)
            except Exception:
                logger.warning("[webhook] Destination unavailable for %s", chat_id, exc_info=True)
                return SendResult(success=False, error="Webhook destination unavailable or unauthorized")
        return await self._deliver_to(delivery, chat_id, content)

    # //// Neoffice — the destination of a customer chat (desk, WhatsApp) is the CONVERSATION's, not a delivery's.
    # //// Upstream gives every delivery its own chat id and reads the destination back from the one admission
    # //// that carries it (retained_destination); our chat id is the person's or the thread's, shared by every
    # //// message of the conversation, and a late reply (a kanban worker finishing minutes later) answers the
    # //// conversation, not one message. Order, as before the durable queue: the in-memory info of the last
    # //// message, else the route's own config with the conversation id the notifier passes in metadata, else
    # //// (a restart emptied the memory) the newest retained admission of the chat.
    def _neoffice_chat_destination(self, chat_id: str, metadata: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
        """The destination of *chat_id* when it is one of our customer chats, else None (upstream's lookup)."""
        from gateway.platforms.webhook_delivery import neoffice_chat_route, retained_destination
        if not neoffice_chat_route(self, chat_id):
            return None
        delivery = self._delivery_info.get(chat_id) or {}
        # NORA #41: an async kanban notifier delivery carries the desk conversation_id
        # in metadata. The volatile _delivery_info may have expired (1h TTL) or never
        # resolved the "{conversation_id}" placeholder; rebuild a delivery from the
        # STABLE route config (callback_url/token) + that conversation_id so the late
        # reply still reaches the desk under the exact id it polls.
        _md_cid = (metadata or {}).get("conversation_id") if metadata else None
        if not delivery and _md_cid:
            _rname = chat_id.split(":")[1] if chat_id.count(":") >= 1 else ""
            _rc = self._routes.get(_rname) or {}
            if _rc.get("deliver"):
                _de = dict(_rc.get("deliver_extra", {}))
                # NORA #41 WhatsApp fix: a kanban worker reply runs in a separate
                # process (no _delivery_info, no original payload), so the raw route
                # deliver_extra still carries the literal "{phone}". The chat_id is
                # session-keyed by phone -> resolve {phone} from it so the async
                # reply reaches the real number, not "{phone}".
                if any(isinstance(v, str) and "{phone}" in v for v in _de.values()):
                    import re as _rephone
                    # //// Neoffice — the number is what follows the LAST `:phone:` (24.10): a thread
                    # //// goes before it in the chat id (_neoffice_thread_chat_id), and a thread id with
                    # //// six digits in a row would otherwise send the late reply to that "number".
                    _m = _rephone.search(r"\+?\d{6,}", chat_id.rpartition(":phone:")[2] or chat_id)
                    if _m:
                        _ph = _m.group(0)
                        _de = {k: (v.replace("{phone}", _ph) if isinstance(v, str) else v) for k, v in _de.items()}
                delivery = {"deliver": _rc["deliver"], "deliver_extra": _de}
        if not delivery:
            try:
                delivery = self._neoffice_complete_destination(chat_id, retained_destination(self, chat_id))
            except Exception:
                logger.debug("[webhook] no retained destination for %s", chat_id, exc_info=True)
        if _md_cid and isinstance(delivery.get("deliver_extra"), dict):
            delivery = {**delivery, "deliver_extra": {**delivery["deliver_extra"], "conversation_id": _md_cid}}
        # //// Neoffice — the request a pole's result answers (#1568): from the notifier's metadata only, never from the
        # //// conversation's in-memory info, which the conversation's next message overwrites.
        _md_rid = str((metadata or {}).get("neoffice_request_id") or "") if metadata else ""
        if _md_rid and isinstance(delivery.get("deliver_extra"), dict):
            delivery = {**delivery, "deliver_extra": {**delivery["deliver_extra"], "request_id": _md_rid}}
        # //// END Neoffice ////
        return delivery or {"deliver": "log", "deliver_extra": {}}

    def _neoffice_complete_destination(self, chat_id: str, retained: dict[str, Any]) -> dict[str, Any]:
        """A retained destination (per-message fields only, see webhook_delivery._NEOFFICE_CHAT_FIELDS) with its
        route's callback / router settings put back, rendered with those fields as the original message was."""
        route_name = _WebhookDeliveryIdentity.route_from_chat_id(chat_id)
        route = self._routes.get(route_name) or {}
        extra = self._render_delivery_extra(route.get("deliver_extra", {}), dict(retained.get("deliver_extra") or {}))
        completed = {"deliver": retained["deliver"], "deliver_extra": extra, "route": route_name}
        for key in ("profile", "language"):
            if retained.get(key):
                completed[key] = retained[key]
        return completed
    # //// END Neoffice ////

    async def _deliver_to(self, delivery: dict[str, Any], chat_id: str, content: str) -> SendResult:
        deliver_type = delivery["deliver"]
        if deliver_type == "log":
            logger.info("[webhook] Response for %s: %s", chat_id, content[:200])
            return SendResult(success=True)
        if deliver_type == "github_comment":
            return await self._deliver_github_comment(content, delivery)

        # //// Neoffice — desk + WhatsApp deliver types (legacy alias "NORA CORE PATCH"): the
        # //// customer chat is reached through our own adapters, not a built-in platform. ////
        if deliver_type == "nora":
            return await self._deliver_nora(content, chat_id, delivery)

        if deliver_type == "whatsapp_router":
            return await self._deliver_whatsapp_router(content, delivery)
        # //// END Neoffice ////
        if self.gateway_runner and _is_known_platform(deliver_type):
            return await self._deliver_cross_platform(deliver_type, content, delivery)
        logger.warning("[webhook] Unknown deliver type: %s", deliver_type)
        return SendResult(success=False, error=f"Unknown deliver type: {deliver_type}")

    # //// Neoffice — interim status bubbles never reach NORA's customer chats (08.10).
    # //// Upstream counts the webhook platform as a programmatic surface and passes every
    # //// status callback through raw ("⏳ Retrying in 2.9s (attempt 1/3)...", fallback
    # //// notices, compression chatter). Our nora and whatsapp_router deliveries end in a
    # //// customer's chat, where such a bubble read as NORA's reply: the desk Quick Chat took
    # //// it for the final answer and stopped polling, and the worker's answer, 70 s later,
    # //// was never shown (a client instance, 2026-09-01, inference engine 503). The filter
    # //// lived in gateway/run.py::_prepare_gateway_status_message, for every webhook route;
    # //// it now drops only what a customer chat would receive, and every other route keeps
    # //// upstream's raw status, sent the way upstream sends it (plain send). The chat has
    # //// its own "thinking" indicator; the reply or the failure notice is all it needs.
    async def send_or_update_status(self, chat_id: str, status_key: str, content: str,
                                    metadata: Optional[Dict[str, Any]] = None) -> SendResult:
        # A status carries thread metadata only, never the conversation_id that lets send()
        # rebuild an expired delivery: without delivery info it is logged, as upstream does.
        # //// Neoffice — decided by the chat's ROUTE, not by the in-memory info: since the durable queue a
        # //// chat that outlived the info (a restart, the 1 h TTL) still finds its destination in send(),
        # //// so a status for it would reach the customer.
        from gateway.platforms.webhook_delivery import neoffice_chat_route
        if neoffice_chat_route(self, chat_id):
            logger.debug("[webhook] %s status for %s kept out of a customer chat", status_key, chat_id)
            return SendResult(success=True)
        return await self.send(chat_id, content, metadata=metadata)
    # //// END Neoffice ////

    def _prune_delivery_info(self, now: float) -> None:
        """Drop delivery_info entries older than the idempotency TTL (bounds the dict by ``rate_limit * TTL``
        even when runs never produce a final response)."""
        created, order = self._delivery_info_created, self._delivery_info_order
        if len(order) < len(created):
            order = self._delivery_info_order = deque(
                (at, key) for key, at in sorted(created.items(), key=lambda kv: kv[1]))
        cutoff = now - self._idempotency_ttl
        while order and order[0][0] < cutoff:
            created_at, key = order.popleft()
            if created.get(key) == created_at:
                self._delivery_info.pop(key, None)
                created.pop(key, None)

    def _prune_seen_deliveries(self, now: float) -> None:
        """Occasionally prune expired delivery IDs without scanning every POST."""
        if now < self._seen_deliveries_next_prune_at:
            return
        cutoff = now - self._idempotency_ttl
        for k in [k for k, t in self._seen_deliveries.items() if t < cutoff]:
            self._seen_deliveries.pop(k, None)
        self._seen_deliveries_next_prune_at = now + min(60.0, max(1.0, self._idempotency_ttl / 10))

    # //// Neoffice — `limit` added: NORA's memory events count in a bucket with its own limit
    # //// (see _handle_webhook, memory_rate_limit). Without it, upstream's per-route limit applies.
    def _record_rate_limit_hit(self, route_name: str, now: float, limit: Optional[int] = None) -> bool:
        """Return True if route is still within limit after recording this hit."""
        if not isinstance(window := self._rate_counts.get(route_name), deque):
            window = self._rate_counts[route_name] = deque(window or ())
        cutoff = now - _RATE_WINDOW_SECONDS
        while window and window[0] < cutoff:
            window.popleft()
        if len(window) >= (limit or self._rate_limit):  # //// Neoffice — `limit`: the memory bucket's own
            return False
        window.append(now)
        return True

    def _record_delivery_id(self, identity: _WebhookDeliveryIdentity, now: float) -> bool:
        """Return True when this route/profile-qualified delivery should be processed."""
        if (seen_at := self._seen_deliveries.get(identity)) is not None and now - seen_at < self._idempotency_ttl:
            return False
        if seen_at is not None:
            self._seen_deliveries.pop(identity, None)
        self._seen_deliveries[identity] = now
        if len(self._seen_deliveries) > max(self._rate_limit * 2, 128):
            self._prune_seen_deliveries(now)
        return True

    async def get_chat_info(self, chat_id: str) -> dict[str, Any]:
        return {"name": chat_id, "type": "webhook"}

    def toolsets_for_source(self, source) -> Optional[list[str]]:
        """Per-route ``toolsets`` override (config.yaml or a manual key in webhook_subscriptions.json —
        deliberately NOT settable via `hermes webhook subscribe`, so an agent-created subscription
        cannot self-grant tools). Keyed on ``user_id`` (exactly ``webhook:{route}`` as authenticated), not
        ``chat_id``, whose caller-supplied delivery id and ``:``-bearing route names make any split ambiguous
        (GHSA-2fmg-cjqm-hhrj)."""
        user_id = str(getattr(source, "user_id", "") or "")
        if not user_id.startswith("webhook:"):
            return None
        route_config = self._routes.get(user_id[len("webhook:"):])
        toolsets = route_config.get("toolsets") if isinstance(route_config, dict) else None
        if not isinstance(toolsets, list):
            return None
        return [str(t).strip() for t in toolsets if str(t).strip()] or None

    # --- HTTP handlers ---

    async def _handle_health(self, request: web.Request) -> web.Response:
        """GET /health — simple health check."""
        # //// Neoffice — what this gateway can do for nora (#1568): nora sends a stop (`chat_cancel`) only to a gateway
        # //// that says so. An older one has no such event and would run an agent turn on its empty message.
        return web.json_response({"status": "ok", "platform": "webhook", "neoffice_features": ["chat_cancel", "chat_note"]})
        # //// END Neoffice ////

    # //// Neoffice — added (#1568): stop the person's requests in flight, see nora_chat_router.cancel_chat_requests.
    # //// Signed like a message (the route's HMAC, checked by _handle_webhook); nora checked that the person owns the
    # //// conversation, and the router stops only request ids of that conversation.
    async def _neoffice_handle_chat_cancel(self, payload: Any) -> web.Response:
        if not isinstance(payload, dict):
            return _json_error("Cannot parse body", 400)
        cid = str(payload.get("conversation_id") or "").strip()
        request_ids = payload.get("request_ids")
        if not cid or not isinstance(request_ids, list) or not request_ids:
            return _json_error("conversation_id and request_ids are required", 400)
        try:
            from gateway.nora_chat_router import cancel_chat_requests

            requests = await asyncio.to_thread(
                cancel_chat_requests, conversation_id=cid, request_ids=request_ids,
                reason=str(payload.get("reason") or "cancel"))
        except Exception as exc:  # noqa: BLE001 — answered, so nora can say the stop did not reach the work
            logger.exception("[webhook] chat_cancel of %s failed", cid)
            return _json_error(f"cancel failed: {exc.__class__.__name__}", 500)
        return web.json_response({"status": "ok", "requests": requests})
    # //// END Neoffice ////

    # //// Neoffice — added method (#4125): what the person did with a button on a card, for the conversation's film.
    async def _neoffice_handle_chat_note(self, payload: Any) -> web.Response:
        if not isinstance(payload, dict):
            return _json_error("Cannot parse body", 400)
        cid = str(payload.get("conversation_id") or "").strip()
        text = str(payload.get("text") or "").strip()
        if not cid or not text:
            return _json_error("conversation_id and text are required", 400)
        from gateway.nora_chat_router import note_screen_action

        noted = note_screen_action(cid, text, payload.get("doctype"), payload.get("name"), payload.get("modified"))
        logger.info("[webhook] chat_note of %s noted=%s", cid, noted)
        return web.json_response({"status": "ok", "noted": noted})
    # //// END Neoffice ////

    def _dynamic_route_allowed(self, name: str, route: dict) -> bool:
        """Reject dynamic routes whose effective secret is missing, blank, or not a string
        (_is_usable_secret); INSECURE_NO_AUTH is loopback-only."""
        effective_secret = route.get("secret", self._global_secret)
        if not _is_usable_secret(effective_secret):
            logger.warning("[webhook] Dynamic route '%s' skipped: 'secret' is missing, blank, or not a string. "
                           "Set a valid HMAC secret, or use '%s' to explicitly disable auth (testing only).",
                           name, _INSECURE_NO_AUTH)
            return False
        if effective_secret == _INSECURE_NO_AUTH and not _is_loopback_host(self._host):
            logger.warning("[webhook] Dynamic route '%s' skipped: INSECURE_NO_AUTH is only allowed on loopback "
                           "hosts. Current host: '%s'.", name, self._host)
            return False
        try:
            # Hot-reloaded from the request handler: a malformed block must skip the route, not 500 the request.
            validate_coalesce_config(name, route)
        except ValueError as e:
            logger.warning("[webhook] Dynamic route '%s' skipped: %s", name, e)
            return False
        return True

    def _reload_dynamic_routes(self) -> None:
        """Reload agent-created subscriptions when the file's stat identity changes.

        Runs on every POST before auth, so it never takes the CLI writer lock: writers publish via
        atomic rename, which also gives the file a new inode, so a restored mtime cannot hide a change;
        ``file_cache_version`` also catches a same-tick same-size edit made in place (a hand edit).
        """
        from hermes_constants import get_hermes_home
        from utils import file_cache_version
        subs_path = get_hermes_home() / _DYNAMIC_ROUTES_FILENAME
        try:
            stat_key = file_cache_version(subs_path)
        except FileNotFoundError:
            if self._dynamic_routes:
                self._dynamic_routes, self._routes = {}, dict(self._static_routes)
                logger.debug("[webhook] Dynamic subscriptions file removed, cleared dynamic routes")
            self._dynamic_routes_stat = None
            return
        except OSError as e:
            logger.error("[webhook] Failed to read dynamic routes: %s", e)
            return
        if stat_key == self._dynamic_routes_stat:
            return  # No change
        try:
            data = json.loads(subs_path.read_text(encoding="utf-8-sig"))
        except ValueError as e:
            # Keep the last good snapshot, and remember this version so it is parsed once, not per POST.
            self._dynamic_routes_stat = stat_key
            logger.error("[webhook] Failed to parse dynamic routes: %s", e)
            return
        except OSError as e:
            logger.error("[webhook] Failed to read dynamic routes: %s", e)
            return
        if not isinstance(data, dict):
            self._dynamic_routes_stat = stat_key  # keep the last good snapshot; parse this version once
            return
        try:
            self._dynamic_routes = {  # static routes take precedence
                k: v for k, v in data.items()
                if isinstance(v, dict) and k not in self._static_routes and self._dynamic_route_allowed(k, v)
            }
            self._routes = {**self._dynamic_routes, **self._static_routes}
            self._dynamic_routes_stat = stat_key
            logger.info("[webhook] Reloaded %d dynamic route(s): %s", len(self._dynamic_routes),
                        ", ".join(self._dynamic_routes.keys()) or "(none)")
        except Exception as e:
            logger.error("[webhook] Failed to reload dynamic routes: %s", e)

    async def _handle_profile_ingress(self, request: web.Request) -> web.StreamResponse:
        profile = self._resolve_request_profile(request)
        if profile is _PROFILE_REJECTED or profile is None:
            return _json_error("Unknown or unconfigured profile", 404)
        from gateway.platforms.shared_ingress import dispatch_profile_ingress
        return await dispatch_profile_ingress(
            self.gateway_runner, profile, request.match_info.get("tail", ""), request)

    def _resolve_request_profile(self, request: web.Request):
        """Resolve + validate the /p/<profile>/ URL prefix: None (no prefix, or multiplexing off and the
        prefix names this gateway's own profile), the profile name (served under multiplexing), or
        ``_PROFILE_REJECTED`` (unknown / not served → 404)."""
        profile = (request.match_info.get("profile") or "").strip()
        if not profile:
            return None
        cfg = getattr(self.gateway_runner, "config", None)
        if not getattr(cfg, "multiplex_profiles", False):
            # Only a self-referential prefix may fall through to the bare route; anything else fails
            # closed (silently ignoring the prefix served the owner's routes under another profile's URL).
            with suppress(Exception):
                from hermes_cli.profiles import profile_matches_home
                if profile_matches_home(profile):
                    return None
            return _PROFILE_REJECTED
        try:
            from hermes_cli.profiles import profiles_to_serve
            served = {name for name, _ in profiles_to_serve(multiplex=True)}
        except Exception:
            return _PROFILE_REJECTED
        return profile if profile in served else _PROFILE_REJECTED

    # //// Neoffice — direct verbatim retain into mem0 for an explicit user (no agent run).
    # Powers NORA's end-of-day consolidation: facts already extracted + confidence-filtered
    # Frappe-side are stored verbatim into that user's mem0 bucket. The mem0 OSS backend is a
    # process singleton (keyed by the oss config), so a throwaway provider re-scoped to this
    # user writes the SAME store the chat agent reads. mem0 add() blocks on Olares embeddings, so it
    # runs in an executor — never block the aiohttp loop. Auth = the route HMAC (validated in
    # _handle_webhook before dispatch). grep "//// Neoffice".
    async def _handle_memory_retain(self, payload: dict) -> "web.Response":
        user = str(payload.get("user") or "").strip()
        raw_facts = payload.get("facts") or []
        if not user or not isinstance(raw_facts, list):
            return web.json_response(
                {"error": "memory_retain requires 'user' and 'facts' (list)"}, status=400
            )
        # //// Neoffice — throwaway test users must never pollute the memory
        # store: smoke tests, canaries and probes use these prefixes by
        # convention, and their facts were showing up in the production
        # qdrant (purged 2026-07-05). No-op with an explicit status so the
        # test still sees a valid response shape.
        if user.startswith(("probe-", "test-", "det-", "canary-")):
            return web.json_response({"status": "skipped_test_user", "user": user, "stored": 0})
        # //// END Neoffice ////
        # //// Neoffice — only the literal "company" names the shared bucket: a missing,
        # //// misspelled or invented scope must never widen the audience (#881).
        scope = "company" if str(payload.get("scope") or "").strip().lower() == "company" else "user"
        texts: List[str] = []
        for f in raw_facts:
            raw = f.get("text", "") if isinstance(f, dict) else f
            text = ("" if raw is None else str(raw)).strip()
            if text:
                texts.append(text)
        if not texts:
            return web.json_response(
                {"status": "stored", "user": user, "stored": 0}, status=200
            )
        # //// Neoffice — the company bucket never receives an amount of money, nor anything
        # //// about pay (#881): every colleague recalls it, whatever their rights, and a
        # //// stored fact carries neither author nor source. The caller proposes the scope,
        # //// this route decides: such a fact goes to the named user's own bucket instead.
        # //// The filter is a local copy of NORA's (gateway/neoffice_memory_policy.py), so a
        # //// signed request that skipped it is still held to the rule. `stored` stays the
        # //// total, as the caller counts it; `kept_private` says how many were moved.
        if scope == "company":
            from gateway.neoffice_memory_policy import split_company_facts

            company_texts, user_texts = split_company_facts(texts)
        else:
            company_texts, user_texts = [], texts
        # //// A company fact that a conversation taught enters as heard once (#958): NORA's
        # //// nightly consolidation sends `source: "conversation"`, then counts each later
        # //// hearing in the stored payload, and the recall says how often it was heard
        # //// (plugins/memory/mem0, _neoffice_heard_label). Only that literal is read: any
        # //// other source stores the fact untagged, as a fact built by code.
        heard = str(payload.get("source") or "").strip().lower() == "conversation"
        company_metadata = {"source": "conversation", "seen": 1} if heard else None

        @with_launch_profile_secrets  # //// Neoffice — see gateway/neoffice_scope.py
        def _store() -> Optional[int]:
            from plugins.memory.mem0 import Mem0MemoryProvider

            prov = Mem0MemoryProvider()
            prov.initialize("memory_retain", user_id=user)
            # //// Neoffice — a `user` that IS the company bucket id is refused as a whole,
            # //// before any write (#881). Otherwise the company half of a batch was
            # //// written and the user half refused: the short count kept NORA's rows
            # //// pending, so every nightly retry wrote the same company facts again
            # //// (mem0 is additive). None = refused; nothing was stored.
            if user == prov._company_id or prov._own_bucket_is_company():
                return None
            stored_now = 0
            # Company first, as NORA writes it: mem0 is additive, so a retry after a failure
            # between the two writes duplicates the smaller set.
            if company_texts:
                stored_now += prov.retain_facts(company_texts, scope="company", extra_metadata=company_metadata)
            if user_texts:
                stored_now += prov.retain_facts(user_texts, scope="user")
            return stored_now

        kept_private = len(user_texts) if scope == "company" else 0
        # //// END Neoffice ////

        try:
            stored = await asyncio.get_running_loop().run_in_executor(None, _store)
        except Exception as e:  # noqa: BLE001 — surface as 502, never crash the loop
            logger.exception("[webhook] memory_retain failed user=%s", user)
            return web.json_response({"status": "error", "error": str(e)}, status=502)
        # //// Neoffice — see the refusal in _store above (#881). A 403, not a 200 with a
        # //// short count: NORA records a failed retain for that user, its rows stay
        # //// pending, and no retry writes anything.
        if stored is None:
            logger.warning("[webhook] memory_retain refused: user=%s is the company bucket id", user)
            return web.json_response(
                {"status": "refused", "user": user, "stored": 0,
                 "error": "memory_retain: 'user' is the shared company memory's id; nothing was stored"},
                status=403,
            )
        # //// END Neoffice ////
        logger.info(
            "[webhook] memory_retain user=%s scope=%s source=%s stored=%d/%d kept_private=%d",  # //// Neoffice — #881, #958
            user, scope, "conversation" if heard else "-", stored, len(texts), kept_private,
        )
        return web.json_response(
            # //// Neoffice — `kept_private`: facts moved from the company to the user bucket (#881)
            {"status": "stored", "user": user, "stored": stored, "kept_private": kept_private},
            status=200,
        )

    # //// Neoffice — read a user's mem0 (profile or search) for an external caller (the
    # real-time voice console: it talks to the LLM directly, so it never triggers the gateway's
    # in-agent mem0 read). Mirrors _handle_memory_retain — same route HMAC (already validated in
    # _handle_webhook), a throwaway provider re-scoped to this user, mem0 read off the aiohttp
    # loop (FAISS + embeddings block). Returns the SAME merged per-user+company view the chat
    # agent sees, so the voice console can know the user from the first word.
    async def _handle_memory_read(self, payload: dict) -> "web.Response":
        user = str(payload.get("user") or "").strip()
        if not user:
            return web.json_response({"error": "memory_read requires 'user'"}, status=400)
        query = str(payload.get("query") or "").strip()
        top_k = min(int(payload.get("top_k") or 10), 50)
        # //// Neoffice — paging for the nightly consolidation. A profile read is
        # capped at 100 entries and sorted newest-first, so without paging the
        # OLDEST memories are never reachable and the dream pass could never
        # clean them. Defaults are unchanged for every other caller. ////
        page = max(1, int(payload.get("page") or 1))
        page_size = min(max(1, int(payload.get("page_size") or 100)), 200)

        @with_launch_profile_secrets  # //// Neoffice — see gateway/neoffice_scope.py
        def _read() -> dict:
            from plugins.memory.mem0 import Mem0MemoryProvider

            prov = Mem0MemoryProvider()
            prov.initialize("memory_read", user_id=user)
            raw = (
                prov.handle_tool_call("mem0_search", {"query": query, "top_k": top_k})
                if query
                else prov.handle_tool_call(
                    "mem0_profile", {"page": page, "page_size": page_size}
                )
            )
            try:
                return json.loads(raw)
            except (ValueError, TypeError):
                return {"result": str(raw)}

        try:
            result = await asyncio.get_running_loop().run_in_executor(None, _read)
        except Exception as e:  # noqa: BLE001 — surface as 502, never crash the loop
            logger.exception("[webhook] memory_read failed user=%s", user)
            return web.json_response({"status": "error", "error": str(e)}, status=502)
        return web.json_response(
            {"status": "ok", "user": user, "memory": result}, status=200
        )

    # //// Neoffice — memory_forget: retire superseded memories by id. This is the
    # write half of NORA's nightly "dream" pass: mem0 OSS is purely ADDITIVE (see
    # plugins/memory/mem0/__init__.py) so contradicting facts pile up — 23 distinct
    # values for one code, measured on osiris. NORA's consolidation identifies which
    # memories are superseded (vector recall for candidates + an LLM judging, in
    # French, whether two facts state the same thing) and posts the losing ids here.
    # The decision stays on NORA's side; this endpoint only executes it, mirroring
    # our "the model classifies, the code acts" rule. Same HMAC channel as
    # memory_retain / memory_read. grep "//// Neoffice".
    async def _handle_memory_prune(self, payload: dict) -> "web.Response":
        # //// Neoffice — the raw turns past their window are deleted by NORA's nightly pass (05.11, #2291); see
        # //// prune_raw_turns in plugins/memory/mem0. Same HMAC channel as memory_forget.
        try:
            days = int(payload.get("older_than_days") or 0)
        except (TypeError, ValueError):
            days = 0
        if days < 1:
            return web.json_response({"error": "memory_prune requires 'older_than_days' >= 1"}, status=400)

        @with_launch_profile_secrets  # //// Neoffice — see gateway/neoffice_scope.py
        def _prune() -> dict:
            from plugins.memory.mem0 import Mem0MemoryProvider

            prov = Mem0MemoryProvider()
            prov.initialize("memory_prune", user_id="memory_prune")
            return prov.prune_raw_turns(days)

        try:
            result = await asyncio.get_running_loop().run_in_executor(None, _prune)
        except Exception as e:  # noqa: BLE001 — surface as 502, never crash the loop
            logger.exception("[webhook] memory_prune failed")
            return web.json_response({"status": "error", "error": str(e)}, status=502)
        logger.info("[webhook] memory_prune older_than_days=%d %s", days, result)
        return web.json_response({"status": "pruned", **result})
    # //// END Neoffice ////

    async def _handle_memory_forget(self, payload: dict) -> "web.Response":
        user = str(payload.get("user") or "").strip()
        raw_ids = payload.get("ids")
        ids = [str(i).strip() for i in raw_ids if str(i).strip()] if isinstance(raw_ids, list) else []
        if not user or not ids:
            return web.json_response(
                {"error": "memory_forget requires 'user' and a non-empty 'ids' list"},
                status=400,
            )

        @with_launch_profile_secrets  # //// Neoffice — see gateway/neoffice_scope.py
        def _forget() -> dict:
            from plugins.memory.mem0 import Mem0MemoryProvider

            prov = Mem0MemoryProvider()
            prov.initialize("memory_forget", user_id=user)
            removed, failed = 0, []
            for memory_id in ids:
                try:
                    # //// Neoffice — mem0_delete now refuses any id outside the named
                    # //// user's bucket, and the company bucket unless the caller says it
                    # //// is trusted (#881). This HMAC-signed route is: NORA's nightly pass
                    # //// retires superseded facts it read from the user's merged view,
                    # //// company ones included. Another user's id is still refused.
                    out = prov.handle_tool_call(
                        "mem0_delete", {"memory_id": memory_id}, allow_company_bucket=True)
                    # handle_tool_call reports failures in-band as {"error": ...}
                    if isinstance(out, str) and '"error"' in out:
                        failed.append(memory_id)
                    else:
                        removed += 1
                except Exception:  # noqa: BLE001 — one bad id must not abort the pass
                    failed.append(memory_id)
            return {"removed": removed, "failed": failed}

        try:
            result = await asyncio.get_running_loop().run_in_executor(None, _forget)
        except Exception as e:  # noqa: BLE001 — surface as 502, never crash the loop
            logger.exception("[webhook] memory_forget failed user=%s", user)
            return web.json_response({"status": "error", "error": str(e)}, status=502)
        logger.info(
            "[webhook] memory_forget user=%s removed=%s failed=%s",
            user, result["removed"], len(result["failed"]),
        )
        return web.json_response({"status": "ok", "user": user, **result}, status=200)
    # //// END Neoffice ////

    @staticmethod
    def _route_allows_profile(route_config: dict, request_profile: Optional[str]) -> bool:
        """Omitting ``profile`` binds a route to default; an explicit null/blank/non-string fails closed."""
        configured = route_config.get("profile") if "profile" in route_config else "default"
        if not isinstance(configured, str) or not configured.strip():
            return False
        return configured.strip() == (request_profile or "default")

    @staticmethod
    def _profile_scope(profile: Optional[str]):
        """Runtime scope for a resolved ``/p/<profile>/`` prefix; bare routes get a no-op."""
        if not profile or not isinstance(profile, str):
            return nullcontext()
        from gateway.run import _profile_runtime_scope
        from hermes_cli.profiles import get_profile_dir
        return _profile_runtime_scope(get_profile_dir(profile))

    async def _read_authenticated_body(self, request: web.Request, route_name: str,
                                       route_config: dict) -> tuple[Optional[bytes], Optional[web.Response]]:
        """Auth-before-body: size-cap, read, then HMAC-validate. Returns ``(body, None)`` or ``(None, response)``."""
        if (request.content_length or 0) > self._max_body_bytes:
            return None, _json_error("Payload too large", 413)
        try:
            raw_body = await request.read()
        except web.HTTPRequestEntityTooLarge:  # client_max_size tripped — chunked or lying Content-Length
            return None, _json_error("Payload too large", 413)
        except Exception as e:
            logger.error("[webhook] Failed to read body: %s", e)
            return None, _json_error("Bad request", 400)
        if len(raw_body) > self._max_body_bytes:  # defense in depth if the server-level limit was bypassed
            return None, _json_error("Payload too large", 413)
        # Missing, blank, or non-string secrets fail closed here too (not only in connect()), so direct
        # handler reuse cannot become an unauthenticated dispatch surface.
        secret = route_config.get("secret", self._global_secret)
        if not _is_usable_secret(secret):
            logger.error("[webhook] Route %s HMAC secret is missing, blank, or not a string; refusing request",
                         route_name)
            return None, _json_error("Webhook route is missing an HMAC secret", 403)
        if secret != _INSECURE_NO_AUTH and not self._validate_signature(request, raw_body, secret):
            logger.warning("[webhook] Invalid signature for route %s", route_name)
            return None, _json_error("Invalid signature", 401)
        return raw_body, None

    @staticmethod
    def _parse_body(raw_body: bytes) -> Any:
        """JSON, falling back to form-encoded; ``_UNPARSEABLE`` when neither parses."""
        try:
            return json.loads(raw_body)
        except json.JSONDecodeError:
            try:
                import urllib.parse
                return dict(urllib.parse.parse_qsl(raw_body.decode("utf-8")))
            except Exception:
                return _UNPARSEABLE

    async def _handle_deliver_only(self, prompt: str, payload: Any, route_config: dict, route_name: str,
                                   event_type: str, delivery_id: str, profile: Optional[str] = None) -> web.Response:
        """deliver_only: the rendered prompt IS the message — skip the agent, reuse the same
        auth/rate-limit/idempotency/template pipeline."""
        delivery = {"deliver": route_config.get("deliver", "log"), "payload": payload, "profile": profile,
                    "deliver_extra": self._render_delivery_extra(route_config.get("deliver_extra", {}), payload),
                    "route": route_name,
                    "mirror": route_config.get("mirror_to_session") is True}
        logger.info("[webhook] direct-deliver event=%s route=%s target=%s msg_len=%d delivery=%s", event_type,
                    route_name, delivery["deliver"], len(prompt), delivery_id)
        failed = {"status": "error", "error": "Delivery failed", "delivery_id": delivery_id}
        try:
            result = await self._direct_deliver(prompt, delivery)
        except Exception:
            logger.exception("[webhook] direct-deliver failed route=%s delivery=%s", route_name, delivery_id)
            return web.json_response(failed, status=502)
        if result.success:
            return web.json_response({"status": "delivered", "route": route_name, "target": delivery["deliver"],
                                      "delivery_id": delivery_id}, status=200)
        # Target rejected it — 502 with a generic error (don't leak adapter detail).
        logger.warning("[webhook] direct-deliver target rejected route=%s target=%s error=%s", route_name,
                       delivery["deliver"], result.error)
        return web.json_response(failed, status=502)

    def _handle_cron_trigger(self, prompt: str, route_config: dict, route_name: str, event_type: str,
                             delivery_id: str, profile: Optional[str] = None) -> web.Response:
        """cron_job: fire an EXISTING cron job on this event instead of starting a webhook agent session.
        The rendered prompt is transient per-run context (same rail as ``cronjob(action='run', prompt=...)``);
        the job's own prompt, skills, model and delivery apply. Same auth/rate-limit/filter/script/idempotency
        pipeline as agent routes; 202 immediately, the run happens on a worker thread."""
        job_ref = str(route_config["cron_job"])
        event_context = (f"This run was triggered by webhook event '{event_type}' on route '{route_name}' "
                         f"(not the schedule).\n\n{prompt}")
        logger.info("[webhook] cron-trigger event=%s route=%s job=%s delivery=%s", event_type, route_name, job_ref,
                    delivery_id)

        async def _fire_cron_job() -> None:
            try:
                from tools.cronjob_tools import execute_job_for_event
                # The job store (cron/jobs.json) and the run belong to the ROUTED profile, not the gateway's
                # default home; to_thread copies contextvars so the scope follows. A cron job is a full agent
                # run (minutes) — keep it off the gateway event loop.
                with self._profile_scope(profile):
                    result = await asyncio.to_thread(execute_job_for_event, job_ref, event_context)
                if not result.get("success"):
                    logger.warning("[webhook] cron-trigger job=%s route=%s did not complete cleanly: %s", job_ref,
                                   route_name, result.get("error"))
            except Exception:
                logger.exception("[webhook] cron-trigger failed job=%s route=%s", job_ref, route_name)

        task = asyncio.create_task(_fire_cron_job())
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
        return web.json_response({"status": "accepted", "route": route_name, "cron_job": job_ref, "event": event_type,
                                  "delivery_id": delivery_id}, status=202)

    def _resolve_route(self, request: web.Request) -> tuple[str, Optional[dict], Any, Optional[web.Response]]:
        """Route + profile lookup for a POST; ``(route_name, route_config, profile, error_response)``."""
        self._reload_dynamic_routes()  # hot-reload dynamic subscriptions (stat-gated, lock-free)
        route_name = request.match_info.get("route_name", "")
        route_config = self._routes.get(route_name)
        profile = self._resolve_request_profile(request)
        if profile is _PROFILE_REJECTED:
            return route_name, None, profile, _json_error("Unknown or unconfigured profile", 404)
        if not route_config:
            return route_name, None, profile, _json_error(f"Unknown route: {route_name}", 404)
        if not self._route_allows_profile(route_config, profile):
            logger.warning("[webhook] Route %s is not authorized for profile %r", route_name, profile or "default")
            # Same as unknown-route so profile mismatches can't enumerate route bindings.
            return route_name, None, profile, _json_error(f"Unknown route: {route_name}", 404)
        # Disabled routes stay in the subscriptions file (dashboard can re-enable) but reject events.
        # Only an explicit ``enabled: false`` turns a route off.
        if route_config.get("enabled", True) is False:
            return route_name, None, profile, _json_error(f"Route disabled: {route_name}", 403)
        return route_name, route_config, profile, None

    @staticmethod
    def _apply_skills(prompt: str, skills: list) -> str:
        """Inject the first matching skill via build_skill_invocation_message() directly — /skill-name slash
        commands would be intercepted by the command parser."""
        try:
            from agent.skill_commands import build_skill_invocation_message, get_skill_commands
            skill_cmds = get_skill_commands()
            for skill_name in skills:
                cmd_key = f"/{skill_name}"
                if cmd_key in skill_cmds:
                    skill_content = build_skill_invocation_message(cmd_key, user_instruction=prompt)
                    if skill_content:
                        return skill_content
                else:
                    logger.warning("[webhook] Skill '%s' not found", skill_name)
        except Exception as e:
            logger.warning("[webhook] Skill loading failed: %s", e)
        return prompt

    async def _handle_webhook(self, request: web.Request) -> web.Response:
        """POST /webhooks/{route_name} — receive and process a webhook event."""
        route_name, route_config, profile, error_response = self._resolve_route(request)
        if error_response is None:
            raw_body, error_response = await self._read_authenticated_body(request, route_name, route_config)
        if error_response is not None:
            return error_response
        headers = request.headers
        delivery_id = _header_delivery_id(headers)
        # A parked profile is retried, before any delivery id is recorded. The check resolves
        # ``profile_routes`` against the very source admission builds for this delivery.
        from gateway.platforms.webhook_ingress import parked_profile_refusal
        error_response = parked_profile_refusal(
            self.gateway_runner, profile, route_config,
            lambda: self._admission_source(route_name, profile, delivery_id))
        if error_response is not None:
            return error_response
        payload = self._parse_body(raw_body)
        # //// Neoffice — NORA's own memory events (the nightly consolidation, NORA Live's
        # //// reads) are counted in a bucket of their own. They shared the chat route's
        # //// 30/min: every night at 22:30 the consolidation's burst made the gateway refuse
        # //// people's chat messages with 429, shown as « service saturé » (dev instance,
        # //// 2026-09-24 22:33). Their own bucket keeps their pacing and their 429 back-off.
        _rate_bucket = route_name
        if isinstance(payload, dict) and payload.get("event_type") in (
                "memory_retain", "memory_read", "memory_forget", "memory_prune"):
            _rate_bucket = f"{route_name}::memory"
        # //// Neoffice — a stop said by the person (#1568) is never refused because people's messages filled the minute
        if isinstance(payload, dict) and payload.get("event_type") in ("chat_cancel", "chat_note"):  # //// Neoffice — #4125: a click neither ////
            _rate_bucket = f"{route_name}::control"
        # //// END Neoffice ////
        # Rate limiting (after auth)
        if not self._record_rate_limit_hit(  # //// Neoffice — the memory bucket has its own limit
                _rate_bucket, time.time(), self._memory_rate_limit if _rate_bucket != route_name else None):
            # //// Neoffice — a refusal is logged: the nightly 429s that refused people's chat
            # //// messages (2026-09-24) left no line in the gateway log, only « service saturé ».
            logger.warning("[webhook] rate limit: %s refused a request (limit %s/min)", _rate_bucket,
                           self._memory_rate_limit if _rate_bucket != route_name else self._rate_limit)
            # //// END Neoffice ////
            return _json_error("Rate limit exceeded", 429)
        if payload is _UNPARSEABLE:
            return _json_error("Cannot parse body", 400)
        mcp_control = await handle_mcp_event_control(self, route_name, route_config, payload, profile)
        if mcp_control is not None:
            return mcp_control
        delivery_id = mcp_event_delivery_id(route_config, payload) or delivery_id
        # //// Neoffice — see _neoffice_provider_delivery_id (the router retries with the same message id).
        delivery_id = _neoffice_provider_delivery_id(route_name, payload, delivery_id)
        # //// END Neoffice ////
        event_type = (headers.get("X-GitHub-Event", "") or headers.get("X-GitLab-Event", "")
                      or payload.get("event_type", "") or payload.get("type", "") or "unknown")
        # //// Neoffice — end-of-day memory consolidation write-path. NORA's nightly cron POSTs
        # //// {event_type:"memory_retain", user:<canonical_id>, facts:[...]} signed with the SAME
        # //// HMAC as nora_chat (validated above). Each fact is stored verbatim into that user's
        # //// mem0 — no agent run, no LLM. Handled HERE, before the event allowlist and the
        # //// prompt path, because it is a pure data write: an existing route's allowlist would
        # //// otherwise drop it silently. Drop when upstream exposes a memory write endpoint.
        if event_type == "memory_retain":
            return await self._handle_memory_retain(payload)
        if event_type == "memory_read":
            return await self._handle_memory_read(payload)
        # //// Neoffice — the raw turns past their window (05.11, #2291).
        if event_type == "memory_prune":
            return await self._handle_memory_prune(payload)
        # //// END Neoffice ////
        if event_type == "memory_forget":
            return await self._handle_memory_forget(payload)
        # //// Neoffice — the person stopped requests in flight (#1568): handled before the prompt path, which would
        # //// otherwise run an agent turn on a message that carries no text.
        if event_type == "chat_cancel" and route_name == "nora_chat":
            return await self._neoffice_handle_chat_cancel(payload)
        # //// END Neoffice ////
        # //// Neoffice — a click on a card enters the conversation's film, without an agent run (#4125).
        if event_type == "chat_note" and route_name == "nora_chat":
            return await self._neoffice_handle_chat_note(payload)
        # //// END Neoffice ////
        allowed_events = route_config.get("events", [])
        if allowed_events and event_type not in allowed_events:
            logger.debug("[webhook] Ignoring event %s for route %s (allowed: %s)", event_type, route_name,
                         allowed_events)
            return web.json_response({"status": "ignored", "event": event_type})
        if not self._route_processor.route_filters_match(route_config, payload, event_type, request.headers):
            logger.info("[webhook] filtered event=%s route=%s", event_type, route_name)
            return web.json_response({"status": "ignored", "reason": "filter", "route": route_name})
        # Script, prompt render and skill lookup read the profile's home (skills/, config); the runner
        # only enters the routed profile's scope later around handle_message, so enter it here.
        # See #67277.
        with self._profile_scope(profile):
            script = route_config.get("script")
            if script:
                # Shells out (up to its timeout) — worker thread so the loop isn't blocked; to_thread
                # copies contextvars so the profile scope follows.
                keep, transformed_payload = await asyncio.to_thread(
                    self._route_processor.run_route_script, script, payload)
                if not keep:
                    logger.info("[webhook] script ignored event=%s route=%s", event_type, route_name)
                    return web.json_response({"status": "ignored", "reason": "script", "route": route_name})
                payload = transformed_payload or payload
            # //// Neoffice — datetime tokens for the route prompt. RESTORED 20.09, lost a
            # //// SECOND time: the block was first added on 04.06 (8fc60f0a05, itself a
            # //// re-add) and disappeared again in the v2026.9.7 port on 08.09. Proven by
            # //// the request dumps on osiris: the last one carrying a real date is
            # //// 2026-09-07 14:50; the first carrying the raw template is 2026-09-14
            # //// 22:06, and 51 of 51 since. The deployed route prompt opens with
            # //// « Date du jour : {today_fr} (heure : {time}). » and _render_prompt
            # //// returns an unknown key AS ITSELF, so the orchestrator has been reading
            # //// that literal string for weeks. Nothing raised, nothing logged — which
            # //// is exactly why it survived two ports.
            # ////
            # //// What is lost is narrower than "the model has no date", and worth stating
            # //// exactly: Hermes' own system prompt does carry one ("Conversation
            # //// started: Sunday, September 20, 2026 (UTC, UTC+00:00)"). Three things
            # //// go missing without this block:
            # ////   1. the TIME. Nothing else supplies it, and « demain 8 h » needs it.
            # ////   2. the right DAY. The system prompt uses the server clock — UTC here —
            # ////      so between midnight and 02:00 Swiss it names YESTERDAY; and it is
            # ////      the date the conversation STARTED, which drifts in a long session.
            # ////   3. a clean prompt. The raw « Date du jour : {today_fr} » line arrives
            # ////      verbatim immediately above « n'invente jamais de date, utilise
            # ////      celle indiquée ci-dessus », which is the instruction it breaks.
            # ////
            # //// setdefault, so an explicit payload key still wins: nora now sends these
            # //// tokens itself from send_chat, at the SITE's timezone, and that is the
            # //// better source. This stays for the routes whose payload does not come
            # //// from nora — whatsapp_inbox arrives from the central router.
            # ////
            # //// Europe/Zurich, not the server clock: osiris runs UTC, so the old block
            # //// was two hours behind and gave the WRONG DAY between midnight and 02:00.
            _neoffice_inject_datetime_tokens(payload)
            # //// END Neoffice ////
            prompt = (render_mcp_event_prompt(self, route_config, payload, event_type, route_name)
                      or self._render_prompt(route_config.get("prompt", ""), payload, event_type, route_name))
            # cron_job routes: the job's own skills apply; the rendered prompt is only per-run context.
            if (skills := route_config.get("skills", [])) and not route_config.get("cron_job"):
                prompt = self._apply_skills(prompt, skills)
        now = time.time()  # idempotency: skip duplicate deliveries (webhook retries)
        delivery_identity = _WebhookDeliveryIdentity.from_parts(profile, route_name, delivery_id)
        coalesce = route_config.get("coalesce")
        # deliver_only, cron_job and coalesced events act before (or without) a durable admission, so
        # the ledger cannot dedupe a provider retry or a replayed signed delivery; the route-scoped
        # in-memory guard is their only replay defence (main dedupes every route here).
        # //// Neoffice — the WhatsApp route too: a router retry (same message id, 4 s later) renders another
        # //// time into the prompt, so the ledger sees a different payload and refuses it as a conflict; the
        # //// in-memory guard (released again below if the admission fails) is what recognises the retry.
        non_durable = bool(route_config.get("deliver_only") or route_config.get("cron_job")
                           or isinstance(coalesce, dict) or route_name in _NEOFFICE_PROVIDER_ID_ROUTES)
        # //// END Neoffice ////
        if non_durable and not self._record_delivery_id(delivery_identity, now):
            logger.info("[webhook] Skipping duplicate delivery %s on route %s", delivery_id, route_name)
            return web.json_response({"status": "duplicate", "delivery_id": delivery_id}, status=200)
        if route_config.get("cron_job"):
            return self._handle_cron_trigger(prompt, route_config, route_name, event_type, delivery_id, profile)
        if route_config.get("deliver_only"):
            return await self._handle_deliver_only(prompt, payload, route_config, route_name, event_type, delivery_id,
                                                   profile)
        if isinstance(coalesce, dict) and self._coalescer.enqueue(
                route_name=route_name, coalesce=coalesce, payload=payload, event_type=event_type, prompt=prompt,
                delivery_id=delivery_id, now=now, route_config=route_config, profile=profile):
            return web.json_response({"status": "coalesced", "route": route_name, "event": event_type,
                                      "delivery_id": delivery_id}, status=202)
        return await self._dispatch_agent_run(request, route_config, route_name, profile, payload, prompt, event_type,
                                        delivery_id, now)

    async def _dispatch_agent_run(self, request, route_config: dict, route_name: str, profile, payload: Any, prompt: str,
                            event_type: str, delivery_id: str, now: float) -> web.Response:
        """Acknowledge only after the authority commits the immutable delivery."""
        logger.info("[webhook] %s event=%s route=%s prompt_len=%d delivery=%s", request.method, event_type, route_name,
                    len(prompt), delivery_id)
        outcome = await self._admit_agent_run(payload, prompt, delivery_id, now, route_config=route_config,
                                              route_name=route_name, profile=profile, event_type=event_type)
        if outcome is None:
            # //// Neoffice — a refused admission gives the delivery id back, so the router's retry is processed.
            if route_name in _NEOFFICE_PROVIDER_ID_ROUTES:
                self._seen_deliveries.pop(_WebhookDeliveryIdentity.from_parts(profile, route_name, delivery_id), None)
            # //// END Neoffice ////
            return _json_error("Admission unavailable; retry this delivery", 503)
        if outcome == "duplicate":
            return web.json_response({"status": "duplicate", "delivery_id": delivery_id}, status=200)
        return web.json_response({"status": "accepted", "route": route_name, "event": event_type,
                                  "delivery_id": delivery_id}, status=202)

    def _spawn_agent_run(self, payload: Any, prompt: str, delivery_id: str, now: float, *, route_config: dict,
                         route_name: str, profile, event_type: str, superseded=()) -> asyncio.Task:
        """Coalesced-path dispatch (settled timer / disconnect flush): admit the merged event as a task
        so ``WebhookCoalescer.flush`` can await the hand-off. The HTTP ack for these deliveries was
        already ``coalesced``: an admission failure is logged and gives back the batch's delivery ids
        (*superseded* too), so a resend of any of them is processed, not answered as a duplicate."""
        async def _admit_or_log():
            outcome = await self._admit_agent_run(payload, prompt, delivery_id, now, route_config=route_config,
                                                  route_name=route_name, profile=profile, event_type=event_type)
            if outcome is None:
                logger.error("[webhook] Coalesced delivery %s on route %s was not admitted", delivery_id, route_name)
                for released in (*superseded, delivery_id):
                    self._seen_deliveries.pop(_WebhookDeliveryIdentity.from_parts(profile, route_name, released), None)
        task = asyncio.create_task(_admit_or_log())
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
        return task

    def _admission_source(self, route_name: str, profile, delivery_id: str, *,
                          chat_id: Optional[str] = None, user_id: Optional[str] = None):  # //// Neoffice — see below
        """The ``SessionSource`` admission builds for one delivery, ``profile_routes`` resolved on it.
        The edge's coalesced-route check (``parked_profile_refusal``) asks this same source, so a
        route rule matches there exactly when it matches at admission."""
        # //// Neoffice — a conversational route names its own chat id (the person's or the thread's, see
        # //// _admit_agent_run) and its user (desk = the Frappe user, WhatsApp = the number: per-user mem0
        # //// scoping); the delivery id rides on the source as the turn's id (HERMES_SESSION_MESSAGE_ID
        # //// for its run: the pre-router marks a presentation turn by it, nora_chat_router._DECK_TURNS,
        # //// 23.10). Upstream's per-delivery chat id and route user are the defaults.
        identity = _WebhookDeliveryIdentity.from_parts(profile, route_name, delivery_id)
        source = self.build_source(chat_id=chat_id or identity.session_chat_id, chat_name=f"webhook/{route_name}",
                                   chat_type="webhook", user_id=user_id or f"webhook:{route_name}",
                                   user_name=route_name, message_id=delivery_id)
        # //// END Neoffice ////
        if profile and isinstance(profile, str):
            # The ``/p/<profile>/`` prefix names the profile and wins over ``profile_routes``; the
            # edge already refused it (retryable 503) when that profile is not served. Drop what
            # ``build_source`` resolved from the routes, or a rejected route would refuse it here.
            source.profile = profile
            source.profile_route_rejected, source._rejected_route_profile = False, None
        return source

    async def _admit_agent_run(self, payload: Any, prompt: str, delivery_id: str, now: float, *, route_config: dict,
                               route_name: str, profile, event_type: str) -> Optional[str]:
        """Record delivery info and admit the run through the durable producer (shared by the immediate
        and coalesced paths). ``"accepted"`` / ``"duplicate"``, or None when admission failed."""
        # (profile, route, delivery_id) in the session key → concurrent webhooks get independent runs.
        identity = _WebhookDeliveryIdentity.from_parts(profile, route_name, delivery_id)
        session_chat_id = identity.session_chat_id
        # //// Neoffice — per-route session_key (was tagged "NORA CORE PATCH"). Upstream always
        # //// keys the session on delivery_id, so every inbound is an independent run — right
        # //// for a GitHub or monitoring webhook, wrong for a conversation: each desk message
        # //// and each WhatsApp message would start from scratch, with no context and no
        # //// short-term memory. A route may set `session_key: phone` (or any dotted payload
        # //// path) so every message from the same user reuses one chat_id. Default stays
        # //// upstream's "unique". Drop when upstream supports conversational webhook routes.
        # //// Since the durable queue (v0.22.3) the same chat id is shared by many admissions: the queue
        # //// runs them one after the other in the session they all target, which is what a conversation is.
        session_key_mode = route_config.get("session_key", "unique")
        _neoffice_person_chat_id = None  # //// Neoffice — the person's chat id, see _neoffice_thread_chat_id (22.10)
        if session_key_mode != "unique":
            # Dotted-path lookup into payload ("phone", "sender.id", ...).
            _sk_value: Any = payload
            for _part in session_key_mode.split("."):
                if isinstance(_sk_value, dict):
                    _sk_value = _sk_value.get(_part)
                else:
                    _sk_value = None
                    break
            _sk_value = (str(_sk_value).strip() if _sk_value else "") or delivery_id
            session_chat_id = f"webhook:{route_name}:{session_key_mode}:{_sk_value}"
            # //// Neoffice — one agent session per conversation thread, see _neoffice_thread_chat_id (22.10).
            # //// A payload that names nobody (the delivery id stands in) keeps its one-shot, closed session.
            _neoffice_person_chat_id = session_chat_id
            if _sk_value != delivery_id:
                session_chat_id = (
                    _neoffice_thread_chat_id(route_name, session_key_mode, _sk_value, payload) or session_chat_id
                )
        # //// END Neoffice ////
        # ``profile`` rides along so the reply leg (``send`` → ``_deliver_cross_platform``) egresses through
        # THIS profile's adapter, home channel and secrets — not the first profile that has the platform.
        # //// Neoffice — keep the delivery config in a NAMED local: our deterministic
        # //// pre-router (below) needs `deliver_extra` to post its immediate ack on the
        # //// very same callback the final answer will use. Upstream inlines this dict
        # //// straight into _delivery_info, which left our call site referencing an
        # //// undefined name — the router raised NameError on EVERY desk message and fell
        # //// back to a full agent run (0.2s routing became a 25-30s turn). Compilation
        # //// cannot catch that; only running it does.
        deliver_config = {
            "deliver": route_config.get("deliver", "log"), "profile": profile,
            # //// Neoffice — the customer's language, read back at the delivery
            # //// chokepoint in send() so a failure sentence reaches them in their own
            # //// language. Carried HERE because this is where the inbound payload is.
            "language": str((payload or {}).get("language") or "").strip() or None,
            "deliver_extra": self._render_delivery_extra(route_config.get("deliver_extra", {}), payload),
            "route": route_name,
            "mirror": route_config.get("mirror_to_session") is True}
        self._delivery_info[session_chat_id] = deliver_config
        # //// END Neoffice ////
        self._delivery_info_created[session_chat_id] = now
        self._delivery_info_order.append((now, session_chat_id))
        self._prune_delivery_info(now)

        # //// Neoffice — deterministic chat pre-router (legacy alias "NORA CORE PATCH") ////
        # Ministral's native routing is only ~1/3 reliable (it narrates an ack WITHOUT
        # calling kanban_create = the "empty promise" → desk timeout; measured on the
        # staging soak: soak-ca-004/008 answered directly, no task). For the chat routes,
        # classify (1-word LLM) then CREATE the kanban task in code + deliver the ack
        # deterministically. DIRECT (greetings/meta) or any failure falls through to the
        # normal agent dispatch below — the message is never dropped. grep "//// Neoffice".
        # //// Neoffice — where it runs since the durable queue (v0.22.3): HERE, before the delivery is
        # //// admitted, at the seam upstream gives its ``pre_gateway_dispatch`` plugin hook (``skip`` = a
        # //// message consumed and never committed, ``rewrite`` = the text that is committed). It is not that
        # //// hook on purpose: a hook exists only where a plugin is enabled in the profile's config and is
        # //// dropped by a forced plugin reload, while the router is the product's own routing and must
        # //// run on every instance. It runs on a worker thread (its classifier is an LLM call of up to
        # //// 8 s that held the gateway's event loop), with the same contextvars.
        if route_name in ("nora_chat", "whatsapp_inbox") and isinstance(payload, dict):
            try:
                from agent.auxiliary_client import call_llm
                from gateway.nora_chat_router import route_chat_message
                from hermes_cli.profiles import get_active_profile_name

                _user_msg = str(payload.get("message") or payload.get("text") or "")
                if _user_msg.strip():
                    _decision = await asyncio.to_thread(
                        route_chat_message,
                        message=_user_msg,
                        session_chat_id=session_chat_id,
                        conversation_id=payload.get("conversation_id"),
                        thread_id=None,
                        user_id=(
                            str(payload.get("user") or payload.get("phone") or "").strip()
                            or f"webhook:{route_name}"
                        ),
                        notifier_profile=(get_active_profile_name() or "default"),
                        idempotency_key=delivery_id,
                        call_llm_fn=call_llm,
                        main_runtime=None,
                        deliver_extra=deliver_config.get("deliver_extra"),
                        chat_user=payload.get("user"),
                        # //// Neoffice — the desk page the user is on (send_chat posts it) ////
                        page_context=(payload.get("context") if isinstance(payload.get("context"), dict) else None),
                        # //// Neoffice — user's response language (multilingual ack + worker) ////
                        language=str((payload or {}).get("language") or "").strip() or None,
                        # //// Neoffice — phone → match a pending briefing CTA offer (WhatsApp
                        # reply continuity); falls back to digits from the session chat_id. ////
                        chat_phone=(
                            str((payload or {}).get("phone") or "").strip()
                            # //// Neoffice — the person's chat id, never the thread's digits (22.10)
                            or str(_neoffice_person_chat_id or session_chat_id or "")
                        ),
                        # //// Neoffice — whether NORA already replied in this thread, read by
                        # //// send_chat from nora's chat log: a yes in a fresh thread confirms
                        # //// nothing (#1065). Absent or not a bool = unknown, routed as before.
                        nora_spoke=(
                            payload.get("nora_spoke") if isinstance(payload.get("nora_spoke"), bool) else None
                        ),
                        # //// Neoffice — a request for help, read in code by nora's help_intent
                        # //// (« comment faire… », « aide-moi… »): never left to DIRECT (#1174).
                        help_request=("ask" if payload.get("help_request") == "ask" else None),
                    )
                    if _decision.get("routed"):
                        logger.info(
                            "[webhook] nora-router %s → %s task=%s (skip agent)",
                            route_name, _decision.get("category"),
                            _decision.get("task_id"),
                        )
                        # The router has created the task and posted its ack: the message is consumed,
                        # nothing is admitted, and the POST is answered ``accepted`` by the caller.
                        return "accepted"
                    # //// Neoffice — an instruction the router attaches for the agent
                    # //// (a one-off reminder, nora_chat_router._ONE_OFF_REMINDER_HINT).
                    if _decision.get("agent_hint"):
                        prompt = _decision["agent_hint"] + "\n\n" + str(prompt or "")
            except Exception:
                logger.exception(
                    "[webhook] nora-router errored; agent fallback route=%s", route_name
                )
        # //// END Neoffice ////

        # //// Neoffice — the agent fallback keeps the page (05.09). When the router lets
        # a job-page message through (DIRECT, or any router failure), the orchestrator
        # must still know WHICH job the user is looking at: its own kanban body said « le
        # chantier actif de l'utilisateur » and the ventes worker guessed the project.
        try:
            _fb_ctx = payload.get("context") if isinstance(payload, dict) else None
            _fb_job = _fb_ctx.get("job") if isinstance(_fb_ctx, dict) and isinstance(_fb_ctx.get("job"), dict) else {}
            _fb_project = str((_fb_ctx or {}).get("project") or _fb_job.get("project") or "").strip() if isinstance(_fb_ctx, dict) else ""
            if _fb_project and route_name in ("nora_chat", "whatsapp_inbox"):
                prompt = (
                    f"[Page context — the user is on building job {_fb_project}: « ce chantier » / "
                    f"« ce projet » means it. Any delegation or job tool call must name "
                    f'project="{_fb_project}"; never guess another job.]\n\n' + str(prompt or "")
                )
        except Exception:  # noqa: BLE001 — a context glitch must never block a message
            pass
        # //// END Neoffice ////

        # //// Neoffice — per-user mem0 scoping (desk=Frappe user, WhatsApp=phone), see _admission_source.
        source = self._admission_source(
            route_name, profile, delivery_id, chat_id=session_chat_id,
            user_id=(str(payload.get("user") or payload.get("phone") or "").strip() if isinstance(payload, dict) else ""),
        )
        # //// Neoffice — a monitoring probe leaves no trace in memory (gateway/neoffice_turn_memory.py); its payload
        # //// does not reach the turn that runs from the queue, so the probe is named on the source, which does.
        from gateway.neoffice_turn_memory import MONITOR_CHAT_SUFFIX, is_monitoring_probe_payload
        if is_monitoring_probe_payload(payload):
            source.chat_name = f"webhook/{route_name}{MONITOR_CHAT_SUFFIX}"
        # //// END Neoffice ////
        # //// Neoffice — per-user response language (multilingual NORA). Carry it as a
        # channel_prompt: a per-message ephemeral system line that lands at the BACK of the
        # prompt (after the cached SOUL), so llama.cpp's prefix cache for the big SOUL prefix
        # stays warm. The language is stable per conversation → cache-safe. The SOUL itself
        # says "reply in the user's language; default French", so this just supplies it.
        # grep "//// Neoffice".
        _lang_code = str((payload or {}).get("language") or "").strip()
        _lang_channel_prompt = None
        _event_text = prompt
        if _lang_code:
            _lang_names = {
                "fr": "French", "de": "German", "it": "Italian", "en": "English",
                "es": "Spanish", "pt": "Portuguese", "nl": "Dutch", "rm": "Romansh",
            }
            _lang_name = _lang_names.get(_lang_code.split("-")[0].lower(), _lang_code)
            _lang_channel_prompt = (
                f"User language: {_lang_name}. Reply to the user in {_lang_name}."
            )
            # NOTE: channel_prompt is resolved from CHANNEL CONFIG (Discord/Telegram style),
            # NOT from event.channel_prompt, on the webhook DIRECT path — so it never reaches
            # the orchestrator here (verified: "User language" was absent from every prompt).
            # So ALSO carry the directive on the user message for EVERY language (French
            # INCLUDED — 2026-06-18: a cold model drifts to English even for fr when nothing is
            # explicit): it reliably reaches the model AND sits after the cached SOUL (the user
            # turn is always last → cache-safe). The desk shows the user's ORIGINAL text (not
            # event.text), so this stays invisible to the user.
            # //// Neoffice — the formal register in the same line (09.10): told « vous » only in the
            # //// SOUL, far from the turn, she answered « Mets-la en pause » with « dis-moi si tu veux ».
            _register = {"fr": " Address them as « vous », whatever form they use.",
                         "de": " Address them as « Sie », whatever form they use.",
                         "it": " Address them as « Lei », whatever form they use."}.get(
                _lang_code.split("-")[0].lower(), "")
            _event_text = (f"(System: reply to the user in {_lang_name}.{_register} "
                           f"Do not reply in any other language.)\n\n{prompt}")
        # //// END Neoffice ////
        # //// Neoffice — text carries the language directive and channel_prompt the ephemeral
        # //// system line (both built just above); upstream passes the raw prompt and no
        # //// channel_prompt. Drop when the webhook DIRECT path resolves channel_prompt itself.
        event = MessageEvent(text=_event_text, message_type=MessageType.TEXT, source=source, raw_message=payload,
                             message_id=delivery_id, timestamp=datetime.fromtimestamp(0, UTC),
                             channel_prompt=_lang_channel_prompt)
        # //// END Neoffice ////
        # //// Neoffice — a WhatsApp chat quiet for the router's 30 minutes starts a new session first (24.10),
        # //// see _neoffice_close_a_quiet_chat; it runs before the new message is committed to the chat.
        await self._neoffice_close_a_quiet_chat(event)
        # //// END Neoffice ////
        from gateway.platforms.webhook_ingress import admit_producer
        try:
            receipt = await admit_producer(self, event)
        except Exception:
            logger.exception("[webhook] Durable admission failed for %s", delivery_id)
            return None
        if getattr(event, '_webhook_duplicate', False):
            return "duplicate"
        if receipt is None:
            # A post_gateway_admission plugin consumed the delivery: nothing was committed, so the
            # reply goes to the destination this request just validated, not a retained row.
            reply = getattr(event, '_consumer_reply', None)
            if reply:
                from gateway.platforms.webhook_delivery import snapshot_destination
                await self._deliver_to(snapshot_destination(self, self._delivery_info.get(session_chat_id)),
                                       session_chat_id, reply)
            return "accepted"
        from gateway.session_authorities import active_authority, authority_for_profile_id
        runner = self._message_handler.__self__
        authority = authority_for_profile_id(runner, receipt.ref.profile_id) or active_authority(runner)
        task = asyncio.create_task(self._finalize_delivery(event, authority, receipt))
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
        return "accepted"

    async def _finalize_delivery(self, event, authority, receipt):
        from hermes_state_runtime import get_session_admission
        try:
            row = get_session_admission(authority.db, admission_id=receipt.admission_id)
            if row['status'] in {'queued', 'started'}:
                waiter = authority.waiters.setdefault(receipt.admission_id,
                    asyncio.get_running_loop().create_future())
                await asyncio.shield(waiter)
                row = get_session_admission(authority.db, admission_id=receipt.admission_id)
            event._webhook_receipt = (authority, authority._receipt(row))
            # //// Neoffice — a conversation thread's session stays open for the thread's next message (22.10):
            # //// closing it began every turn of the thread with history=0, see _neoffice_thread_chat_id. Its
            # //// row stays open as a messaging chat's does (one per thread, not one per delivery), until the
            # //// thread has been idle for a day: a thread's turn runs the idle sweep. Upstream ends the session
            # //// of each admitted webhook once its receipt settles (written for one session per delivery);
            # //// finalize_webhook's UPDATE leaves a thread's session alone (webhook_ingress.py), for this call
            # //// and for its two other callers (a provider's retry, the startup recovery).
            if _neoffice_is_thread_session(event):
                await self._neoffice_close_idle_threads(authority)
            # //// END Neoffice ////
            await self._end_webhook_session(event, event.source.chat_id)
        except Exception:
            logger.exception("[webhook] Could not finalize admitted delivery %s", receipt.admission_id)

    # //// Neoffice — a WhatsApp chat's thread ends after the router's silence, see _neoffice_chat_idle_seconds.
    async def _neoffice_close_a_quiet_chat(self, event: "MessageEvent") -> bool:
        """End the session of a WhatsApp chat whose last message is older than the router's thread idle, before
        the new message is routed (it then gets a new session); True when it ended one. Never raises."""
        if _neoffice_event_thread(event) != _NEOFFICE_CHAT_THREAD:
            return False
        runner = self.gateway_runner
        store, key_fn = getattr(runner, "session_store", None), getattr(runner, "_session_key_for_source", None)
        db = _neoffice_authority_db(runner)
        if store is None or key_fn is None or not all(
            callable(getattr(db, name, None)) for name in ("_execute_write", "_end_and_bump")
        ):
            return False
        try:
            session_key = key_fn(event.source)
            session_id = _peek_session_id(store, session_key)
            if not session_id:
                return False
            # A session with an admission still queued or running is not quiet: the UPDATE itself tests it.
            ended = await asyncio.to_thread(
                _neoffice_end_session_if_idle, db, session_id, time.time() - _neoffice_chat_idle_seconds(),
            )
        except Exception as exc:  # a check must never cost the message
            logger.debug("[webhook] quiet chat check failed: %s", exc)
            return False
        if ended:
            logger.info("[webhook] a WhatsApp chat quiet for %.0f min starts a new session", _neoffice_chat_idle_seconds() / 60)
        return bool(ended)

    # //// Neoffice — closes the threads nobody wrote in for a day, see _neoffice_end_idle_thread_sessions.
    async def _neoffice_close_idle_threads(self, authority: Any = None) -> int:
        """At most one sweep every _NEOFFICE_THREAD_SWEEP_EVERY seconds; never raises."""
        now = time.time()
        if now - getattr(self, "_neoffice_last_thread_sweep", 0.0) < _NEOFFICE_THREAD_SWEEP_EVERY:
            return 0
        self._neoffice_last_thread_sweep = now
        db = getattr(authority, "db", None) or _neoffice_authority_db(self.gateway_runner)
        if db is None or not all(callable(getattr(db, name, None)) for name in ("_read_ctx", "_execute_write", "_end_and_bump")):
            return 0
        try:
            closed = await asyncio.to_thread(
                _neoffice_end_idle_thread_sessions, db, now - _NEOFFICE_THREAD_IDLE_SECONDS,
                _NEOFFICE_THREAD_SWEEP_LIMIT,
            )
        except Exception as exc:  # a sweep must never cost a turn
            logger.debug("[webhook] idle thread sweep failed: %s", exc)
            return 0
        if closed:
            logger.info("[webhook] closed %d conversation thread session(s) idle for a day", closed)
        return closed
    # //// END Neoffice ////

    async def _end_webhook_session(self, event: MessageEvent, session_chat_id: str) -> None:
        from gateway.platforms.webhook_ingress import finalize_webhook
        binding = getattr(event, '_webhook_receipt', None)
        if binding is not None:
            authority, receipt = binding
            finalize_webhook(authority, receipt)

    # --- Signature validation ---

    def _validate_signature(self, request: web.Request, body: bytes, secret: str) -> bool:
        """Validate webhook signature (GitHub, GitLab, Svix, Standard Webhooks, Linear, generic HMAC-SHA256)."""
        headers = request.headers

        def _header(name: str) -> str:
            return headers.get(name, "") or headers.get(name.lower(), "") or headers.get(name.upper(), "")

        # Svix / AgentMail: signed content is "{id}.{timestamp}.{raw_body}". Standard Webhooks
        # (webhook-*; GitLab signing tokens) is the same scheme under other header names, but GitLab
        # sends webhook-id/webhook-timestamp on EVERY delivery and webhook-signature only when a signing
        # token is configured, so only the signature header commits to this path — a legacy
        # X-Gitlab-Token install must keep validating below (#47451, #101837).
        svix = [_header(name) for name in ("svix-id", "svix-timestamp", "svix-signature")]
        if not any(svix) and _header("webhook-signature"):
            svix = [_header(name) for name in ("webhook-id", "webhook-timestamp", "webhook-signature")]
        if any(svix):
            return _validate_svix_signature(body, secret, *svix)
        # Linear (any header case): hex HMAC of the body. GitHub: sha256=<hex>. GitLab: plain token.
        for provided, expected in (
                (_header("linear-signature"), lambda: _hex_hmac(secret, body)),
                (headers.get("X-Hub-Signature-256", ""), lambda: "sha256=" + _hex_hmac(secret, body)),
                (headers.get("X-Gitlab-Token", ""), lambda: secret)):
            if provided:
                return _hmac_str_equal(provided, expected())
        route_name = request.match_info.get("route_name", "")
        # Generic V2: X-Webhook-Signature-V2 = hex HMAC-SHA256 of "<timestamp>.<body>", X-Webhook-Timestamp
        # required. Presence of the V2 header COMMITS to V2 — it must not fall through to V1 on a
        # missing/bad timestamp, or an attacker could strip the timestamp from a captured mixed V1+V2
        # request and replay it against the still-present body-only V1 signature.
        v2_sig = headers.get("X-Webhook-Signature-V2", "")
        if v2_sig:
            v2_timestamp = headers.get("X-Webhook-Timestamp", "")
            if not v2_timestamp:
                logger.warning("[webhook] Route '%s' sent X-Webhook-Signature-V2 with no X-Webhook-Timestamp — "
                               "rejecting rather than falling back to legacy V1", route_name)
                return False
            if not _timestamp_fresh(
                    v2_timestamp, "[webhook] Route '%s' generic HMAC V2 timestamp outside replay window", route_name):
                return False
            return _hmac_str_equal(v2_sig, _hex_hmac(secret, v2_timestamp.encode() + b"." + body))
        # Generic V1 (legacy, deprecated): body-only HMAC → replays indefinitely.
        generic_sig = headers.get("X-Webhook-Signature", "")
        if generic_sig:
            if route_name not in self._v1_signature_warned:
                self._v1_signature_warned.add(route_name)
                logger.warning("[webhook] Route '%s' uses legacy body-only HMAC (no timestamp), which is vulnerable "
                               "to replay attacks. Add an 'X-Webhook-Timestamp' header and switch to "
                               "'X-Webhook-Signature-V2' (HMAC-SHA256 of '<timestamp>.<body>').", route_name)
            return _hmac_str_equal(generic_sig, _hex_hmac(secret, body))
        logger.debug("[webhook] Secret configured but no signature header found")
        return False

    # --- Prompt rendering ---

    def _render_prompt(self, template: str, payload: dict, event_type: str, route_name: str) -> str:
        """Render a prompt template with dot-notation payload access (``{pull_request.title}``);
        ``{__raw__}`` dumps the whole payload as indented JSON (truncated to 4000 chars)."""
        if not template:
            truncated = json.dumps(payload, indent=2)[:4000]
            return f"Webhook event '{event_type}' on route '{route_name}':\n\n```json\n{truncated}\n```"

        def _resolve(match: re.Match) -> str:
            key = match.group(1)
            if key == "__raw__":
                return json.dumps(payload, indent=2)[:4000]
            if key == "event_type":
                return event_type
            value: Any = payload
            for part in key.split("."):
                if not isinstance(value, dict):
                    return f"{{{key}}}"
                value = value.get(part, f"{{{key}}}")
            return json.dumps(value, indent=2)[:2000] if isinstance(value, (dict, list)) else str(value)

        return _TEMPLATE_KEY_RE.sub(_resolve, template)

    def _render_delivery_extra(self, extra: dict, payload: dict) -> dict:
        """Render delivery_extra template values with payload data."""
        return _neoffice_bench_router(  # //// Neoffice — a test's loopback router, see _neoffice_bench_router
            {key: self._render_prompt(value, payload, "", "") if isinstance(value, str) else value
             for key, value in extra.items()})

    # --- Response delivery ---

    async def _direct_deliver(self, content: str, delivery: dict) -> SendResult:
        """deliver_only: dispatch *content* to the same delivery helpers agent-mode ``send()`` uses."""
        deliver_type = delivery.get("deliver", "log")
        if deliver_type == "log":  # startup validation rejects deliver_only + log; guard defensively
            logger.info("[webhook] direct-deliver log-only: %s", content[:200])
            return SendResult(success=True)
        if deliver_type == "github_comment":
            return await self._deliver_github_comment(content, delivery)
        return await self._deliver_cross_platform(deliver_type, content, delivery)

        # Fall through to the cross-platform dispatcher, which validates the
        # target name and routes via the gateway runner.
        return await self._deliver_cross_platform(
            deliver_type, content, delivery
        )

    # //////////////////////////////////////////////////////////////////////////
    # //// Neoffice — desk + WhatsApp delivery (legacy alias "NORA CORE PATCH")
    # //// methods: _deliver_nora (Frappe desk callback), _deliver_whatsapp_router
    # //// (+ vocal TTS) and _synthesize_voice_b64. grep "//// Neoffice" to audit.
    # //////////////////////////////////////////////////////////////////////////
    async def _deliver_whatsapp_router(
        self, content: str, delivery: dict
    ) -> SendResult:
        """Deliver the agent's final response to the central Neoservice WhatsApp router.

        UPD-00248 osiris: Qwen3.6 ignores the prompt instruction to call the
        whatsapp_send tool, so the gateway POSTs every final response straight to the
        router and bypasses the tool entirely. ``deliver_extra`` carries
        ``{router_url, router_api_key, phone, is_audio}`` (templated from the inbound
        payload via _render_delivery_extra).

        Vocal-in -> vocal-out (NORA #30): when ``is_audio`` is truthy (the user sent a
        voice note), synthesize the reply and push it as a WhatsApp voice note (PTT) via
        ``/api/sendAudio`` (the router transcodes MP3 -> OGG/Opus). Any synthesis/delivery
        failure falls back to plain text so the user always gets a reply."""
        # //// Neoffice — 18.11.2026: the voice note is said by the instance's TTS (tts.noraai.ch), no longer by edge-tts
        # //// (_neoffice_instance_tts_mp3); whatever fails in the synthesis, the reply still goes as text (below).
        extra = delivery.get("deliver_extra", {}) or {}
        url = extra.get("router_url", "")
        token = extra.get("router_api_key", "")
        phone = extra.get("phone", "")
        is_audio = str(extra.get("is_audio", "")).strip().lower() in (
            "1", "true", "yes", "on",
        )
        if not url or not token or not phone:
            logger.error(
                "[webhook] whatsapp_router deliver misconfigured (url=%s, token=%s, phone=%s)",
                bool(url),
                bool(token),
                bool(phone),
            )
            return SendResult(
                success=False, error="whatsapp_router deliver misconfigured"
            )
        base = url.rstrip("/")
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }

        # Vocal-out: try a synthesized voice note first when the inbound was audio.
        if is_audio:
            # //// Neoffice — a synthesis that raises (a setting that does not parse, say) must not cost the text reply (18.11.2026)
            try:
                audio_b64 = await self._synthesize_voice_b64(content)
            except Exception as e:  # noqa: BLE001
                logger.warning("[webhook] voice synthesis error: %s — text fallback", type(e).__name__)
                audio_b64 = None
            # //// END Neoffice ////
            if audio_b64:
                try:
                    import aiohttp

                    async with aiohttp.ClientSession() as session:
                        async with session.post(
                            base + "/api/sendAudio",
                            json={
                                "phone": phone,
                                "audio_base64": audio_b64,
                                "mimetype": "audio/mpeg",
                                "caption": content[:4096],
                            },
                            headers=headers,
                            timeout=aiohttp.ClientTimeout(total=30),
                        ) as resp:
                            if resp.status == 200:
                                logger.info(
                                    "[webhook] whatsapp_router voice deliver ok (phone=%s)",
                                    phone,
                                )
                                return SendResult(success=True)
                            body = await resp.text()
                            logger.warning(
                                "[webhook] whatsapp_router sendAudio %s: %s — text fallback",
                                resp.status,
                                body[:200],
                            )
                except Exception as e:  # noqa: BLE001
                    logger.warning(
                        "[webhook] whatsapp_router sendAudio error: %s — text fallback",
                        e,
                    )

        # Text delivery (default, and fallback when voice synth/push failed).
        try:
            import aiohttp

            async with aiohttp.ClientSession() as session:
                async with session.post(
                    base + "/api/sendText",
                    json={"phone": phone, "text": content},
                    headers=headers,
                    timeout=aiohttp.ClientTimeout(total=15),
                ) as resp:
                    if resp.status == 200:
                        logger.info(
                            "[webhook] whatsapp_router deliver ok (phone=%s, %d chars)",
                            phone,
                            len(content),
                        )
                        return SendResult(success=True)
                    body = await resp.text()
                    logger.error(
                        "[webhook] whatsapp_router deliver failed %s: %s",
                        resp.status,
                        body[:200],
                    )
                    # //// Neoffice — say what kind of failure the router answered, so the
                    # //// kanban notifier drops a dead number at once instead of retrying it
                    # //// twelve times (#625). Only a number the router rejects is a dead
                    # //// recipient: a 401/403 is our own key, true for every recipient.
                    return SendResult(
                        success=False,
                        error=f"whatsapp_router deliver {resp.status}",
                        error_kind=_whatsapp_router_error_kind(resp.status, body),
                    )
                    # //// END Neoffice ////
        except Exception as e:  # noqa: BLE001
            # //// Neoffice — an asyncio.TimeoutError has an empty str(): the log read
            # //// "deliver error: " and the notifier "unknown error" (#625). Name it, and
            # //// the 15 s budget when that is what ran out.
            if str(e):
                reason = f"{type(e).__name__}: {e}"
            elif isinstance(e, asyncio.TimeoutError):
                reason = "timed out after 15 s"
            else:
                reason = type(e).__name__
            logger.error("[webhook] whatsapp_router deliver error: %s", reason)
            return SendResult(
                success=False, error=f"whatsapp_router deliver {reason}", error_kind="transient"
            )
            # //// END Neoffice ////

    # //// Neoffice — the voice of a WhatsApp voice reply is the instance's own (18.11.2026). It was edge-tts, a Microsoft
    # //// service that read the person's reply in another voice than every other way Nora speaks (the Nora app's
    # //// read-aloud and briefings, this gateway's own TTS, the voice consoles): all of them speak with tts.noraai.ch,
    # //// our TTS on Olares. The same call as the Nora app's (nora.api.tts.speak): POST <url>/synthesize with
    # //// {text, voice, format: mp3}. Its address and key are this gateway's own `tts.openai` settings, which provision.sh
    # //// writes from the Nora app's (nora.api.tts._get_tts_config); without them, NORA_TTS_URL (default
    # //// https://tts.noraai.ch) and OLARES_API_KEY, the key the Nora app sends too (site_config nora_api_key). Voice:
    # //// WHATSAPP_TTS_VOICE, default fr_female, the Nora app's (Tiphaine). The call waits WHATSAPP_TTS_TIMEOUT seconds
    # //// (150: the engine says about 2.2 times real time, a 1200-character reply takes about a minute).
    async def _neoffice_instance_tts_mp3(self, spoken: str) -> Optional[bytes]:
        """The MP3 of *spoken* said by the instance's TTS, or None (the caller then replies in text)."""

        def _tts_settings() -> dict:
            from hermes_cli.config import load_config

            return (load_config().get("tts") or {}).get("openai") or {}

        tts_cfg = {}
        try:
            tts_cfg = await asyncio.to_thread(_tts_settings)  # a file read: off the event loop
        except Exception as e:  # noqa: BLE001
            logger.debug("[webhook] tts settings unreadable: %s", e)
        if not isinstance(tts_cfg, dict):
            tts_cfg = {}
        base = str(tts_cfg.get("base_url") or os.environ.get("NORA_TTS_URL") or "https://tts.noraai.ch").strip().rstrip("/")
        if base.endswith("/v1"):
            base = base[: -len("/v1")]  # the settings name the OpenAI-shaped root; /synthesize sits beside it
        key = str(tts_cfg.get("api_key") or os.environ.get("OLARES_API_KEY") or "").strip()
        voice = os.environ.get("WHATSAPP_TTS_VOICE") or "fr_female"
        try:
            timeout = float(os.environ.get("WHATSAPP_TTS_TIMEOUT") or 150)
        except ValueError:
            timeout = 150.0
        if not key:
            logger.warning("[webhook] no TTS key (tts.openai.api_key, OLARES_API_KEY) — text fallback")
            return None
        try:
            import aiohttp

            async with aiohttp.ClientSession() as session:
                async with session.post(
                    base + "/synthesize",
                    json={"text": spoken, "voice": voice, "format": "mp3"},
                    headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                    timeout=aiohttp.ClientTimeout(total=timeout),
                ) as resp:
                    status = resp.status
                    kind = resp.headers.get("Content-Type", "")
                    data = await resp.read()
        except Exception as e:  # noqa: BLE001
            reason = f"{type(e).__name__}: {e}" if str(e) else type(e).__name__
            logger.warning("[webhook] TTS %s failed: %s — text fallback", base, reason)
            return None
        # The router is told audio/mpeg: a WAV (the TTS answers one when its MP3 encoder fails) goes as text instead.
        if status != 200 or len(data) < 100 or "mpeg" not in kind:
            logger.warning("[webhook] TTS %s answered %s (%s, %d bytes) — text fallback", base, status, kind or "no type", len(data))
            return None
        logger.info("[webhook] TTS %s: %d chars -> %d bytes of MP3 (voice %s)", base, len(spoken), len(data), voice)
        return data
    # //// END Neoffice ////

    async def _synthesize_voice_b64(self, text: str):
        """Synthesize *text* to base64 MP3 with the instance's own voice (NORA #30, vocal-out).

        Strips markdown/URLs/code (they read terribly aloud) and caps length on a
        sentence boundary so a long reply doesn't become a multi-minute note. Returns
        None on any failure (caller falls back to text)."""
        # //// Neoffice — 18.11.2026: said by the instance's TTS, tts.noraai.ch, no longer by edge-tts (_neoffice_instance_tts_mp3)
        import base64
        import os
        import re
        # //// Neoffice — no temporary file any more: edge-tts wrote one (18.11.2026)

        raw = text or ""
        for rx, repl in (
            (r"```.*?```", " "),
            (r"`[^`]*`", " "),
            (r"https?://\S+", "lien"),
            (r"[#*_>~|]+", " "),
        ):
            raw = re.sub(rx, repl, raw, flags=re.S)
        # Strip ALL emojis (ZWJ sequences, skin tones, flags, keycaps, dingbats,
        # pictographs, symbols…) via the `emoji` lib — a unicode-range regex always
        # misses multi-codepoint sequences. Fall back to a broad range regex if the
        # lib is absent. Accent-bearing Latin (é/ü/ç) sits far below these ranges,
        # and dashes/ellipses are preserved for prosody.
        try:
            import emoji as _emoji

            raw = _emoji.replace_emoji(raw, replace="")
        except Exception:
            raw = re.sub(
                "[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U00002300-\U000023FF"
                "\U00002B00-\U00002BFF\U00002190-\U000021FF\U00002900-\U0000297F]",
                "",
                raw,
            )
        # drop orphan variation-selectors / ZWJ / enclosing-keycap left behind
        raw = re.sub("[\uFE00-\uFE0F\u200d\u20e3]", "", raw)
        raw = re.sub(r"\s+", " ", raw)
        spoken = raw.strip()
        if not spoken:
            return None
        max_chars = int(os.environ.get("WHATSAPP_TTS_MAX_CHARS", "1200"))
        if len(spoken) > max_chars:
            cut = spoken[:max_chars]
            end = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
            spoken = (cut[: end + 1] if end >= max_chars // 2 else cut).strip()
        # //// Neoffice — the instance's voice, tts.noraai.ch, instead of edge-tts (18.11.2026, _neoffice_instance_tts_mp3)
        data = await self._neoffice_instance_tts_mp3(spoken)
        return base64.b64encode(data).decode("ascii") if data else None
        # //// END Neoffice ////

    # //// Neoffice — whether work still goes on for this conversation when a reply is delivered (24.10). The agent's
    # //// answer may only hand over to a pole: the pole's card and its result come minutes later, and an editor's pane
    # //// that stopped reading 1.5 s after the answer never showed them. The pane reads on while the instance says so.
    @staticmethod
    def _neoffice_open_tasks(chat_id: str) -> Optional[tuple]:
        """(how many kanban tasks still work for this chat (todo, ready, running), when the newest of them was created
        (epoch seconds, or None)), or None when it cannot be read: a task blocked on a question, in review or scheduled
        waits on someone else, and holds no pane open. The instance keeps open only the work of the turn under way (a
        task created after its message): an earlier turn's pole still at work holds no new turn."""
        try:
            import sqlite3

            from hermes_cli import kanban_db

            path = kanban_db.kanban_db_path()
            if not path.exists():
                return 0, None
            conn = sqlite3.connect("file:%s?mode=ro" % path, uri=True, timeout=2)
            try:
                row = conn.execute(
                    "SELECT COUNT(DISTINCT t.id), MAX(t.created_at) FROM tasks t JOIN kanban_notify_subs s ON s.task_id = t.id "
                    "WHERE s.chat_id = ? AND t.status IN ('todo', 'ready', 'running')",
                    (chat_id,),
                ).fetchone()
            finally:
                conn.close()
            count = int(row[0] or 0) if row else 0
            try:
                newest = int(row[1]) if count and row[1] is not None else None
            except (TypeError, ValueError):  # a date the board kept as text: the count alone, as before
                newest = None
            return count, newest
        except Exception as exc:  # noqa: BLE001 — the reply is delivered whatever this says
            logger.info("[webhook] open tasks of %s not read: %s", chat_id, exc)
            return None

    async def _deliver_nora(
        self, content: str, chat_id: str, delivery: dict
    ) -> SendResult:
        """Deliver the agent's final response to the NORA desk/mobile chat callback.

        NORA #41 — the chat agent doesn't reliably call the nora_reply tool (skips it
        for short messages, loops on complex ones), so the gateway delivers EVERY
        final response here. ``chat_id`` is ``webhook:nora_chat:<conversation_id>:<ts>``;
        the conversation_id is the 3rd colon-segment. ``deliver_extra`` carries the
        callback_url + callback_token (written by configure.sh)."""
        extra = delivery.get("deliver_extra", {}) or {}
        url = extra.get("callback_url", "")
        token = extra.get("callback_token", "")
        # conversation_id is rendered into deliver_extra from the payload (the UI
        # generates it in send_chat and polls get_replies on it). Fall back to the
        # 3rd chat_id segment only for legacy delivery-id chat_ids.
        conversation_id = (extra.get("conversation_id") or "").strip()
        if not conversation_id:
            parts = chat_id.split(":")
            conversation_id = parts[2] if len(parts) >= 3 else ""
        if not url or not token or not conversation_id:
            logger.error(
                "[webhook] nora deliver misconfigured (url/token/cid) chat_id=%s",
                chat_id,
            )
            return SendResult(success=False, error="nora deliver misconfigured")
        try:
            import aiohttp

            # //// Neoffice — the request this reply answers (#1568): the reply of a request the person stopped is not
            # //// sent, and the one of a live request names it, so the page matches it to its own request.
            request_id = str(extra.get("request_id") or "").strip()
            if request_id:
                from gateway.nora_chat_router import request_cancelled

                if request_cancelled(request_id):
                    logger.info("[webhook] nora deliver skipped: request %s was stopped (cid=%s)", request_id,
                                conversation_id)
                    return SendResult(success=True)
            # //// END Neoffice ////
            # //// Neoffice — the work still open for this conversation, when it can be read (see _neoffice_open_tasks)
            body = {"conversation_id": conversation_id, "text": content, "user": (chat_id.rsplit(":", 1)[-1] if chat_id else "")}
            if request_id:
                body["request_id"] = request_id  # //// Neoffice — #1568 ////
            open_work = await asyncio.to_thread(self._neoffice_open_tasks, chat_id) if chat_id else None
            if open_work is not None:
                body["open_tasks"], newest = open_work
                if newest is not None:
                    body["open_since"] = newest
            # //// END Neoffice ////
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    url,
                    json=body,  # //// Neoffice — with the open work (see above) ////
                    headers={
                        "X-Hermes-Token": token,
                        "Content-Type": "application/json",
                    },
                    timeout=aiohttp.ClientTimeout(total=15),
                ) as resp:
                    if resp.status == 200:
                        logger.info(
                            "[webhook] nora deliver ok (cid=%s, %d chars)",
                            conversation_id,
                            len(content),
                        )
                        # //// Neoffice — nora dropped the reply of a stopped request (#1568, a gateway restarted
                        # //// since the stop forgot it): it never reached the person, so it stays out of the film.
                        try:
                            _answer = await resp.json(content_type=None)
                        except Exception:  # noqa: BLE001 — an older nora answers without it
                            _answer = None
                        if isinstance(_answer, dict) and isinstance(_answer.get("message"), dict) \
                                and _answer["message"].get("dropped"):
                            logger.info("[webhook] nora dropped the reply of stopped request %s", request_id)
                            return SendResult(success=True)
                        # //// END Neoffice ////
                        # //// Neoffice — EVERY reply the desk shows enters the conversation
                        # //// film, questions included: only completed worker results did,
                        # //// so « Oui, vas-y » reached the next worker without the question
                        # //// it answered (capability bench, 2026-09-24). Best-effort.
                        try:
                            from gateway.nora_chat_router import note_nora_reply
                            note_nora_reply(conversation_id, content)
                        except Exception:  # noqa: BLE001 — the film never blocks a delivery
                            pass
                        # //// END Neoffice ////
                        return SendResult(success=True)
                    body = await resp.text()
                    logger.error(
                        "[webhook] nora deliver failed %s: %s", resp.status, body[:200]
                    )
                    return SendResult(
                        success=False, error=f"nora deliver {resp.status}"
                    )
        except Exception as e:  # noqa: BLE001
            logger.error("[webhook] nora deliver error: %s", e)
            return SendResult(success=False, error=str(e))

    # //// END Neoffice ////

    async def _deliver_github_comment(self, content: str, delivery: dict) -> SendResult:
        """Post agent response as a GitHub PR/issue comment via ``gh`` CLI."""
        extra = delivery.get("deliver_extra", {})
        repo, pr_number = extra.get("repo", ""), extra.get("pr_number", "")
        if not repo or not pr_number:
            logger.error("[webhook] github_comment delivery missing repo or pr_number")
            return SendResult(success=False, error="Missing repo or pr_number")
        try:  # input validation (prevent CLI argument injection)
            pr_int = int(pr_number)
            if pr_int <= 0:
                raise ValueError("non-positive")
        except (ValueError, TypeError):
            logger.error("[webhook] invalid pr_number: %r", pr_number)
            return SendResult(success=False, error="Invalid pr_number")
        if not _REPO_RE.fullmatch(repo):
            logger.error("[webhook] invalid repo format: %r", repo)
            return SendResult(success=False, error="Invalid repo format")
        try:
            # Off-loop: `gh` does network I/O up to its 30s timeout; inline it froze every adapter and
            # timer on the gateway event loop.
            # Running it inline froze every adapter and timer on the gateway event loop for the duration
            # (Pattern A, #91912 class). asyncio.to_thread keeps the loop serving while the subprocess runs;
            # the worker thread is bounded by the subprocess timeout below.
            result = await asyncio.to_thread(
                subprocess.run, ["gh", "pr", "comment", str(pr_int), "--repo", repo, "--body", content],
                capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=30,
                env=self._github_env(delivery.get("profile")))
            if result.returncode == 0:
                logger.info("[webhook] Posted comment on %s#%s", repo, pr_number)
                return SendResult(success=True)
            logger.error("[webhook] gh pr comment failed: %s", result.stderr)
            return SendResult(success=False, error=result.stderr)
        except FileNotFoundError:
            logger.error("[webhook] 'gh' CLI not found — install GitHub CLI for github_comment delivery")
            return SendResult(success=False, error="gh CLI not installed")
        except Exception as e:
            logger.error("[webhook] github_comment delivery error: %s", e)
            return SendResult(success=False, error=str(e))

    def _github_env(self, profile: Optional[str]) -> Optional[dict]:
        """``gh`` environment for a delivery: a routed profile authenticates with ITS ``GH_TOKEN`` /
        ``GITHUB_TOKEN`` from the profile secret scope; under multiplex ``os.environ`` carries the default
        profile's, so those keys are dropped when the profile has none (fail closed, ``gh`` then falls to
        its own stored login). ``None`` (inherit) for bare/default-bound routes."""
        if not profile or not isinstance(profile, str) or profile == "default":
            return None
        from agent.secret_scope import get_secret
        env = {k: v for k, v in os.environ.items() if k not in _GH_TOKEN_VARS}
        with self._profile_scope(profile):
            for name in _GH_TOKEN_VARS:
                if value := get_secret(name):
                    env[name] = value
        return env

    def _find_adapter(self, target_platform: Platform, profile: Optional[str]):
        """The routed profile's own adapter, fail-closed. A ``/p/<profile>/`` route must never post as
        another profile's bot, and a bare (default-bound) route must not borrow a platform parked only on
        a secondary profile — both directions leaked before #65939."""
        return self.gateway_runner._authorization_adapter(target_platform, profile)

    async def _deliver_cross_platform(self, platform_name: str, content: str, delivery: dict) -> SendResult:
        """Route response to another platform (telegram, discord, etc.)."""
        if not self.gateway_runner:
            return SendResult(success=False, error="No gateway runner for cross-platform delivery")
        try:
            target_platform = Platform(platform_name)
        except ValueError:
            return SendResult(success=False, error=f"Unknown platform: {platform_name}")
        profile = delivery.get("profile")
        if not (adapter := self._find_adapter(target_platform, profile)):
            return SendResult(success=False, error=f"Platform {platform_name} not connected")
        extra = delivery.get("deliver_extra", {})
        chat_id = extra.get("chat_id", "")
        # Whole leg under the routed profile's scope: the home channel comes from THAT profile's config
        # (``self.gateway_runner.config`` is the default profile's), and the adapter's send reads its
        # credentials through the profile secret scope.
        with self._profile_scope(profile):
            if not chat_id:
                home = self._delivery_config(profile).get_home_channel(target_platform)
                if not home:
                    return SendResult(success=False, error=f"No chat_id or home channel for {platform_name}")
                chat_id = home.chat_id
            thread_id = extra.get("message_thread_id") or extra.get("thread_id")  # Telegram forum topics
            result = await adapter.send(chat_id, content, metadata={"thread_id": thread_id} if thread_id else None)
            if result.success:
                self._mirror_delivery(platform_name, str(chat_id), content, delivery, thread_id)
            return result

    def _delivery_config(self, profile: Optional[str]):
        """Gateway config of the profile a delivery is bound to (call inside ``_profile_scope``)."""
        if not profile or not isinstance(profile, str):
            return self.gateway_runner.config
        from gateway.config import load_gateway_config
        return load_gateway_config()

    def _mirror_delivery(self, platform_name: str, chat_id: str, content: str, delivery: dict,
                         thread_id: Optional[str]) -> None:
        """Best-effort mirror of a delivered response into the TARGET chat's session transcript, so a
        follow-up there ("so he's out?") sees what the webhook run just told the user. Without this the
        text only lives in the ephemeral opaque per-delivery webhook session and the target chat's
        agent has no idea it sent anything. Same path and USER-role convention as cron briefs
        (``cron.scheduler_delivery._maybe_mirror_cron_delivery``, #2221): the text is not the target
        session's agent speaking, and a labelled user turn merges safely on strict-alternation providers.
        Opt-in per route (``mirror_to_session: true``), default off like cron's ``mirror_delivery``: the text
        lands with user authority in a chat the route author may not own, and on ``deliver_only`` routes it is
        the raw rendered payload. Called inside the routed profile's scope so the lookup hits THAT profile's
        state.db — a DM chat_id is the user's id on every bot, so an unscoped mirror lands in another
        profile's DM with the same person. Never raises — a delivered message must not be reported failed
        because the mirror broke."""
        if delivery.get("mirror") is not True:
            return
        route = delivery.get("route") or "webhook"
        try:
            from gateway.mirror import mirror_to_session
            ok = mirror_to_session(platform_name, chat_id, f"[Webhook delivery: {route}]\n{content}",
                                   source_label="webhook", thread_id=thread_id, role="user")
            logger.log(logging.INFO if ok else logging.DEBUG,
                       "[webhook] Route '%s' delivery %smirrored into %s:%s session", route, "" if ok else "not ",
                       platform_name, chat_id)
        except Exception as e:
            logger.debug("[webhook] Route '%s' delivery mirror into %s:%s failed: %s", route, platform_name, chat_id, e)
