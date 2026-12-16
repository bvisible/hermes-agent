"""Kanban notifier: claim terminal task events per subscription and deliver them.

``GatewayKanbanWatchersMixin._kanban_notifier_watcher`` owns the loop and
the GC cadence; the per-tick claim (``_notifier_collect``) and the
per-subscription delivery (``_KanbanNotification``) live here.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
from functools import partial
from pathlib import Path
import weakref
from typing import Any, Callable, Optional

from agent.i18n import t

from gateway.kanban_watchers_common import _list_boards, _to_thread_process_service, logger
from gateway.wake import session_owned_by_profile


def _kbc():
    from hermes_cli import kanban_db_connect
    return kanban_db_connect


def _kbn():
    from hermes_cli import kanban_db_notify
    return kanban_db_notify


def _pin_first():
    """Machine-flow board resolution: env pins outrank the enumerated slug.

    The slug here came from ``list_boards()``, not from a user — on a box whose
    env pins ``HERMES_KANBAN_DB`` every board must resolve to the pinned file
    or the notifier reads per-slug DBs nobody writes (see
    ``kanban_db.pin_first_board_resolution``)."""
    from hermes_cli import kanban_db
    return kanban_db.pin_first_board_resolution()

# "status" covers dashboard drag-drop and `_set_status_direct()`.
# ``review_requested`` wakes the origin like a block but is not one;
# the task is not archived so later review cycles keep notifying.
TERMINAL_KINDS = ("completed", "blocked", "gave_up", "crashed", "timed_out", "status", "archived", "unblocked", "block_loop_detected", "review_requested", "changes_requested")
# //// Neoffice — added (09.10): where a subscription delivers. A tick leaves a destination whose previous
# //// delivery is still running unclaimed (see kanban_watchers.NOTIFIER_TICK_WAIT_S).
def _destination_key(sub: dict) -> tuple:
    return ((sub.get("platform") or "").lower(), sub.get("chat_id"), sub.get("thread_id") or "")
# //// END Neoffice ////

# Kinds that hand a decision back to the origin, which must take a turn.
# status/archived/unblocked are bookkeeping.
_WAKE_KINDS = ("completed", "gave_up", "crashed", "timed_out", "blocked", "review_requested", "changes_requested", "block_loop_detected")


def diagnostic_event(ev) -> bool:
    """Infrastructure attention is distinct from an explicit owner decision."""
    if ev.kind in {"crashed", "timed_out", "gave_up"}:
        return True
    if ev.kind in {"blocked", "block_loop_detected"}:
        return (ev.payload or {}).get("kind") != "needs_input"
    return ev.kind == "status" and (ev.payload or {}).get("status") in {"blocked", "triage"}
# Consecutive send failures (adapter raised OR reported SendResult(success=False))
# before a sub is dropped as a dead chat. 12 ≈ 60s at the 5s cadence: a transient
# API outage must not permanently unsubscribe a live review-gate channel.
# Subscriptions are removed only when the task reaches the irreversible archived status. ``done`` is
# reversible in review/controller flows, so removing its subscription would silence a later reopen. We used
# to also unsub on any terminal event kind (gave_up / crashed / timed_out / blocked), but that silently
# dropped the user out of the loop whenever the dispatcher respawned the task: a worker that crashes, gets
# reclaimed, runs again, and crashes a second time would only notify on the first crash because the
# subscription was deleted after the first event. Same shape as the reblock-after-unblock cycle that PR
# #22941 fixed for `blocked`. Keeping the subscription alive until the task is archived lets the cursor
# (advanced atomically by claim_unseen_events_for_sub) handle dedup, and any retry-loop event reaches the
# user. Per-subscription send-failure counter. Adapter.send raising means the chat is dead (deleted, bot
# kicked, etc.) — after N consecutive send failures the sub is dropped so we don't spin against a dead chat
# every 5 seconds forever. A genuinely dead chat still drops, just ~60s later — a fine trade for an
# unattended gate where a false drop means silent work pileup.
MAX_SEND_FAILURES = 12


# //// Neoffice — added (#625): a recipient that can never be delivered to. Raised only for a
# //// number the central WhatsApp router rejects (webhook platform, error_kind not_found), so
# //// the subscription is dropped at its first answer instead of after twelve attempts.
class _DeadRecipient(RuntimeError):
    pass
# //// END Neoffice ////

_LOCAL_PATH_RE = re.compile(r"(?<![\w:/])(?:/(?:Users|home|private|tmp|var|etc|workspace)/[^\s,;]+|" r"[A-Za-z]:\\[^\s,;]+)")


def _safe_review_reason(value: Any, limit: int = 160) -> str:
    """Return a mobile-friendly review reason safe for external delivery."""
    from agent.redact import redact_sensitive_text

    reason = redact_sensitive_text("" if value is None else str(value), force=True, redact_url_credentials=True)
    reason = " ".join(_LOCAL_PATH_RE.sub("[local path]", reason).split())
    if len(reason) > limit:
        reason = reason[: limit - 1].rstrip() + "…"
    return reason


def _wake_scope_id(adapter: Any, sub: dict) -> Optional[str]:
    """Return the tenant scope (Slack workspace) a subscription's wake keys to.

    ``build_session_key()`` includes ``scope_id`` on multi-tenant platforms,
    so the wake must carry the same scope as inbound messages. Persisted
    ``delivery_metadata`` wins (it records the creating scope); the adapter's
    live chat → scope map only covers rows without metadata. ``None`` means
    unscoped, matching an unscoped platform's key.
    """
    delivery_meta = sub.get("delivery_metadata")
    if isinstance(delivery_meta, dict):
        for key in ("scope_id", "guild_id", "slack_team_id", "team_id"):
            value = delivery_meta.get(key)
            if value:
                return str(value)
    resolver = getattr(adapter, "scope_id_for_chat", None)
    if not callable(resolver):
        return None
    try:
        resolved = resolver(str(sub.get("chat_id") or ""))
    except Exception as exc:
        # An adapter-side lookup failure yields no scope, never an error.
        logger.debug("kanban notifier: scope lookup failed for chat %s: %s", sub.get("chat_id"), exc, exc_info=True)
        return None
    return str(resolved) if resolved else None


_ANCHORLESS_WARNED: set[tuple] = set()


def _warn_anchorless_thread_sub_once(sub: dict, platform: str) -> None:
    """A thread-shaped subscription without ``parent_chat_id`` cannot match a channel-level
    ``profile_routes`` entry, so the fail-closed route gate skips it on every tick. Say so ONCE per
    row at WARNING — a subscription that can never deliver was invisible below DEBUG (#110919)."""
    metadata = sub.get("delivery_metadata") or {}
    thread_like = bool(sub.get("thread_id")) or (sub.get("chat_type") or metadata.get("chat_type")) in {
        "thread", "forum", "forum_post", "forum-post", "topic"}
    if not thread_like or metadata.get("parent_chat_id"):
        return
    key = (sub.get("task_id"), platform, sub.get("chat_id"), sub.get("thread_id") or "")
    if key in _ANCHORLESS_WARNED:
        return
    _ANCHORLESS_WARNED.add(key)
    logger.warning(
        "kanban notifier: subscription for %s on %s thread %s has no parent_chat_id anchor and matched no "
        "profile route; it will not be delivered. Re-subscribe with `hermes kanban notify-subscribe ... "
        "--parent-chat-id <channel id> [--guild-id <guild id>]`.",
        sub.get("task_id"), platform, sub.get("chat_id"),
    )


_UNROUTABLE_WARNED: set[tuple] = set()


def _warn_unroutable_sub_once(sub: dict, platform: Any, message: str, *extra_args: Any) -> None:
    """A routed subscription the credential gate fail-closes is a permanent dead-end: delivery
    rewinds every tick with only a DEBUG line. Say so ONCE per row at WARNING, mirroring
    ``_warn_anchorless_thread_sub_once`` (#115460)."""
    key = (sub.get("task_id"), platform, sub.get("chat_id"), sub.get("thread_id") or "")
    if key in _UNROUTABLE_WARNED:
        return
    _UNROUTABLE_WARNED.add(key)
    logger.warning(message, sub.get("task_id"), getattr(platform, "value", platform),
                   sub.get("chat_id"), *extra_args)


def _platform_names(mapping: Any) -> set[str]:
    """Lower-cased platform names of an adapters mapping (Platform enums or strings)."""
    return {getattr(platform, "value", str(platform)).lower() for platform in mapping}


def _adapter_for_subscription(runner: Any, platform: Any, sub: dict, owner_profile: Optional[str]) -> Any:
    """Resolve a durable route without turning a missing secondary bot into primary authority."""
    adapter = runner._authorization_adapter(platform, owner_profile)
    config = getattr(runner, "config", None)
    if not getattr(config, "multiplex_profiles", False):
        return adapter
    primary = runner.adapters.get(platform)
    if adapter is not None and adapter is not primary:
        return adapter
    profile = owner_profile or getattr(runner, "_kanban_notifier_profile", None)
    primary_profile = getattr(runner, "_primary_profile_name", None) or runner._active_profile_name()
    profile = profile or primary_profile
    # A profile holding its OWN adapter for this platform is an independent credential boundary —
    # ``_authorization_adapter`` already answered for it, so the primary never stands in. Adapters
    # on OTHER platforms do not gate this one: the primary bot is the only credential serving the
    # pinned chat, for inbound turns and for these notifications alike (#115460).
    own_adapters = (getattr(runner, "_profile_adapters", {}) or {}).get(profile) or {}
    if getattr(platform, "value", str(platform)).lower() in _platform_names(own_adapters):
        return None
    metadata = sub.get("delivery_metadata") or {}
    guild = metadata.get("scope_id") or metadata.get("guild_id")
    parent = metadata.get("parent_chat_id")
    chat, thread = sub.get("chat_id"), sub.get("thread_id") or None
    user_id = sub.get("user_id") or None
    thread_like = bool(thread) or (sub.get("chat_type") or metadata.get("chat_type")) in {
        "thread", "forum", "forum_post", "forum-post", "topic",
    }
    # Preserve canonical route order, including equal-specificity ties. An older
    # row missing an anchor must not skip a potentially winning route. Reuse the
    # route's matcher (including platform-specific identity aliases), not a second
    # hand-maintained equality implementation.
    for route in getattr(config, "profile_routes", None) or []:
        if route.matches(platform.value, guild_id=guild, chat_id=chat,
                         thread_id=thread, parent_chat_id=parent, user_id=user_id):
            if route.profile != profile:
                _warn_unroutable_sub_once(
                    sub, platform,
                    "kanban notifier: subscription for %s on %s chat %s is stamped with profile %s but a "
                    "profile_routes entry pins that chat to profile %s; it will not be delivered. "
                    "Re-subscribe with `hermes kanban notify-subscribe ... --notifier-profile %s`.",
                    profile, route.profile, route.profile)
                return None
            from gateway.run import _multiplex_profile_homes
            served = {name for name, _home in _multiplex_profile_homes(config)}
            return primary if profile in served else None
        if route.matches(platform.value, guild_id=guild or route.guild_id, chat_id=chat,
                         thread_id=thread, parent_chat_id=parent or (route.chat_id if thread_like else None),
                         user_id=user_id or route.user_id):
            return None
    # A stateless (api_server) subscription carries a RAW session id, not a routable chat, so no
    # profile_routes entry can anchor it — and a platform-wide api_server route would deny the
    # default profile's own api_server destinations. The shared listener mirrors /p/<profile>/ for
    # every served profile, so the owner's own session store is the proof: authorize exactly the
    # session that lives in the served profile's state.db, never the platform. The default profile
    # keeps the historical fallthrough below (no store read).
    if profile != primary_profile and getattr(platform, "value", platform) == "api_server" \
            and session_owned_by_profile(config, profile, chat):
        return primary
    return primary if profile == primary_profile else None


# --- Collection (runs in a worker thread) ---


class _Collector:
    """One tick's claim state: which profiles/platforms this gateway serves and the GC gate."""

    def __init__(self, runner: Any, kb: Any, *, notifier_profile: Optional[str], gc_due: bool, gc_retention_days: int,
                 busy: frozenset = frozenset()) -> None:  # //// Neoffice — busy: see _destination_key
        self.runner = runner
        self.busy = busy  # //// Neoffice — destinations whose delivery still runs: left unclaimed
        self.kb = kb
        self.notifier_profile = notifier_profile
        self.gc_due = gc_due
        self.gc_retention_days = gc_retention_days
        self.deliveries: list[dict] = []
        self.include_unowned = runner._owns_kanban_dispatcher_lock()
        self.profile_adapters = getattr(runner, "_profile_adapters", {})
        self.notifier_profiles = {notifier_profile}
        self.notifier_profiles.update(str(p).strip() for p in self.profile_adapters if str(p).strip())
        config = getattr(runner, "config", None)
        if getattr(config, "multiplex_profiles", False):
            self.notifier_profiles.update(
                route.profile for route in config.profile_routes
                if route.enabled and route.platform in _platform_names(runner.adapters)
            )
        # Include every platform any secondary profile has live. This is only a
        # coarse pre-filter; exact destination authorization runs before claim
        # and again at delivery, rewinding if the route or adapter changed.
        self.active_platforms = _platform_names(runner.adapters).union(
            *(_platform_names(m) for m in self.profile_adapters.values()))

    def collect(self) -> list[dict]:
        if not self.active_platforms:
            logger.debug("kanban notifier: no connected adapters; skipping tick")
            return self.deliveries
        # Poll each resolved DB path once: several slugs can map to one DB when
        # HERMES_KANBAN_DB pins the board path. The whole tick resolves pin-first:
        # on a dispatcher-pinned box each enumerated slug must map to the pinned
        # DB, never to that slug's own (empty) physical file.
        kb = self.kb
        with _pin_first():
            seen_db_paths: set[str] = set()
            for board_meta in _list_boards(kb):
                slug = board_meta.get("slug") or kb.DEFAULT_BOARD
                db_path = board_meta.get("db_path")
                try:
                    resolved_db_path = str(Path(db_path).expanduser().resolve()) if db_path else str(kb.kanban_db_path(slug).resolve())
                except Exception:
                    resolved_db_path = f"slug:{slug}"
                if resolved_db_path in seen_db_paths:
                    logger.debug("kanban notifier: skipping duplicate board slug %s for DB %s", slug, resolved_db_path)
                    continue
                seen_db_paths.add(resolved_db_path)
                self.collect_board(slug)
        return self.deliveries

    def _board_has_subs(self, slug: str) -> bool:
        """Cheap read-only probe before the writable connect() (schema init, WAL
        sidecars, checkpoints); a probe failure falls back to the writable open."""
        try:
            count = _kbn().count_notify_subs(
                board=slug, notifier_profiles=self.notifier_profiles, include_unowned=self.include_unowned)
        except Exception as exc:
            logger.debug("kanban notifier: read-only subscription probe failed "
                         "for board %s (%s); falling back to writable open", slug, exc)
            return True
        if count == 0:
            logger.debug("kanban notifier: board %s has no subscriptions owned by %s; skipping open",
                         slug, sorted(self.notifier_profiles))
        return count != 0

    def _gc_stale_subs(self, conn: Any, slug: str) -> None:
        """Best-effort stale-sub sweep: a failed sweep never blocks delivery; the next hourly gate retries."""
        try:
            _purged = _kbn().purge_stale_done_notify_subs(conn, max_age_days=self.gc_retention_days)
            if _purged:
                logger.info("kanban notifier: purged %d stale done/blocked-task subscription(s) on board %s (retention %dd)",
                            _purged, slug, self.gc_retention_days)
        except Exception as _gc_exc:
            logger.debug("kanban notifier: stale-sub GC failed for board %s: %s", slug, _gc_exc)

    def _claim_for_sub(self, conn: Any, slug: str, sub: dict) -> Optional[dict]:
        """Claim one subscription's unseen events; None when skipped or nothing new."""
        owner_profile = sub.get("notifier_profile") or None
        platform = (sub.get("platform") or "").lower()
        # //// Neoffice — a destination whose previous delivery still runs is not claimed this tick (09.10):
        # //// the next claim would move the cursor that delivery may still rewind, and the chat would get
        # //// the newer message first. The tick after it ends claims what is left.
        if self.busy and _destination_key(sub) in self.busy:
            logger.debug("kanban notifier: %s on %s left for a later tick; a delivery to it still runs",
                         sub.get("task_id"), platform or "<missing>")
            return None
        # //// END Neoffice ////
        if platform not in self.active_platforms:
            logger.debug("kanban notifier: subscription for %s on %s skipped; adapter not connected",
                         sub.get("task_id"), platform or "<missing>")
            return None
        from gateway.config import Platform
        if _adapter_for_subscription(self.runner, Platform(platform), sub, owner_profile or self.notifier_profile) is None:
            _warn_anchorless_thread_sub_once(sub, platform)
            return None
        old_cursor, cursor, events = _kbn().claim_unseen_events_for_sub(
            conn, task_id=sub["task_id"], platform=sub["platform"], chat_id=sub["chat_id"],
            thread_id=sub.get("thread_id") or "", kinds=TERMINAL_KINDS,
        )
        if not events:
            return None
        task = self.kb.get_task(conn, sub["task_id"])
        # //// Neoffice — fetch the worker's FULL handoff HERE, while the connection is
        # //// open. The completed-event payload carries only the FIRST LINE (kanban_db caps
        # //// it for the dashboard), so a multi-line answer would be delivered as just its
        # //// header. Delivery runs after conn.close(), hence carrying it in the dict.
        # //// Consumed by _neoffice_fmt_completed. Drop when the payload carries the full
        # //// summary itself.
        try:
            full_summary = self.kb.latest_summary(conn, sub["task_id"])
        except Exception:
            full_summary = None
        # //// END Neoffice ////
        logger.debug("kanban notifier: claimed %d event(s) for %s on board %s cursor %s→%s",
                     len(events), sub["task_id"], slug, old_cursor, cursor)
        return {"sub": sub, "old_cursor": old_cursor, "cursor": cursor, "events": events,
                "task": task, "board": slug, "full_summary": full_summary}

    def collect_board(self, slug: str) -> None:
        """Claim events on one board, appending delivery dicts to ``deliveries``."""
        if not self._board_has_subs(slug):
            return
        try:
            conn = _kbc().connect(board=slug)
        except Exception as exc:
            logger.debug("kanban notifier: cannot open board %s: %s", slug, exc)
            return
        try:
            if self.gc_due:
                self._gc_stale_subs(conn, slug)
            # No explicit init_db(): connect() already runs the migration once per
            # process, and init_db() would re-run it on a second connection racing
            # the first.
            # //// Neoffice — list_notify_subs runs OUTSIDE upstream's per-subscription
            # //// try, so an empty or corrupt board DB (a leftover test board with no
            # //// tables → "no such table: kanban_notify_subs") raises here, escapes to
            # //// the bare finally, and wedges terminal delivery for every OTHER board —
            # //// including the production `default`. Seen in production. Wrapped below.
            subs = _kbn().list_notify_subs(conn, notifier_profiles=self.notifier_profiles, include_unowned=self.include_unowned)
            if not subs:
                logger.debug("kanban notifier: board %s has no subscriptions", slug)
            for sub in subs:
                try:
                    claimed = self._claim_for_sub(conn, slug, sub)
                    if claimed is not None:
                        self.deliveries.append(claimed)
                except Exception as sub_exc:
                    # One bad subscription must not block the rest of the tick.
                    logger.warning("kanban notifier: subscription for %s on board %s failed: %s",
                                   sub.get("task_id"), slug, sub_exc)
        except Exception as board_exc:
            logger.warning("kanban notifier: board %s failed, skipping it this tick: %s", slug, board_exc)
        # //// END Neoffice ////
        finally:
            conn.close()


def _notifier_collect(runner: Any, kb: Any, *, notifier_profile: Optional[str], gc_due: bool, gc_retention_days: int,
                      busy: frozenset = frozenset()) -> list[dict]:  # //// Neoffice — busy: see _destination_key
    """Claim unseen terminal events for every owned subscription on every board.

    Each gateway polls only subscriptions owned by profiles whose adapters it
    hosts; legacy rows without a profile stamp are visible only to the process
    holding the singleton dispatcher lock.
    """
    return _Collector(
        runner, kb, notifier_profile=notifier_profile, gc_due=gc_due, gc_retention_days=gc_retention_days,
        busy=busy,  # //// Neoffice ////
    ).collect()


# --- Per-event message formatting: kind -> (msg, wake_handoff, wake_review_detail) ---
# ``None`` for handoff / review_detail leaves the accumulated wake value untouched.


def _payload(ev: Any, key: str) -> Any:
    """Shared "payload present and truthy" read."""
    return ev.payload.get(key) if ev.payload and ev.payload.get(key) else None


def _clip(ev: Any, key: str, msg_key: str, limit: int) -> str:
    """Catalog message ``msg_key`` (``{value}`` placeholder) rendered with the truncated payload
    value, or ``""`` when absent."""
    value = _payload(ev, key)
    return t(msg_key, value=str(value)[:limit]) if value else ""


_NL = "\n{}"


def _first_line(text: str, limit: int) -> str:
    lines = text.strip().splitlines()
    return lines[0][:limit] if lines else text[:limit]


def _fmt_completed(ev, n) -> tuple:
    # Prefer the run summary from the event payload; fall back to task.result for legacy rows.
    wake_handoff = None
    payload_summary = _payload(ev, "summary")
    if payload_summary:
        wake_handoff = _first_line(str(payload_summary), 200)
    elif n.task and n.task.result:
        wake_handoff = _first_line(n.task.result, 160)
    handoff = f"\n{wake_handoff}" if wake_handoff is not None else ""
    return t("gateway.kanban.ping.completed", head=n.head, title=n.title, handoff=handoff), wake_handoff, None


def _fmt_review_requested(ev, n) -> tuple:
    # Implementation done; task moved to the review lane. Carry the handoff
    # into the wake turn like ``completed`` so the reviewer needn't re-read the board.
    handoff = ""
    wake_handoff = None
    summary = _payload(ev, "summary")
    if summary:
        summary = str(summary)
        handoff = f"\n{summary[:200]}"
        wake_handoff = _first_line(summary, 200)
    return t("gateway.kanban.ping.review_requested", head=n.head, title=n.title, handoff=handoff), wake_handoff, None


def _fmt_changes_requested(ev, n) -> tuple:
    payload = ev.payload or {}
    reason = _safe_review_reason(payload.get("reason"))
    reviewer = _safe_review_reason(payload.get("reviewer"), 48)
    implementer = _safe_review_reason(payload.get("implementer"), 48)
    reason_text = reason or t("gateway.kanban.ping.changes_default_reason")
    provenance = t("gateway.kanban.ping.reviewer_suffix", reviewer=reviewer) if reviewer else ""
    if implementer:
        provenance += t("gateway.kanban.ping.implementer_suffix", implementer=implementer)
    msg = t("gateway.kanban.ping.changes_requested",
            board_tag=n.board_tag, task_id=n.task_id, reason=reason_text, provenance=provenance)
    return msg, None, reason_text


def _fmt_block_loop_detected(ev, n) -> tuple:
    """Re-blocked for the same cause past the limit and routed to `triage`.

    It emits no blocked/status event, so ping loudly here. A repeated-block
    circuit breaker establishes that orchestration attention is needed; it
    does NOT establish that a human decision or owner input exists. Use
    neutral orchestration wording unless the block was typed as a genuine
    owner-input request (`needs_input`, the only kind that carries a concrete
    question for the owner).
    """
    kind = _payload(ev, "kind")
    decision = kind == "needs_input"
    msg = t(
        "gateway.kanban.ping.triage", head=n.head,
        why=t("gateway.kanban.ping.triage_decision" if decision else "gateway.kanban.ping.triage_attention"),
        recurrences=_clip(ev, "recurrences", "gateway.kanban.ping.triage_recurrences", 200),
        reason=_clip(ev, "reason", "gateway.kanban.ping.reason_suffix", 160),
    )
    return msg, None, None


def _fmt_gave_up(ev, n) -> tuple:
    # The dispatcher auto-blocked the task after ``failures`` consecutive non-success attempts
    # (spawn failure, crash, or timeout alike): it is now Blocked and waiting for a human.
    failures = _payload(ev, "failures")
    count = (t("gateway.kanban.ping.failed_n_times", count=int(failures)) if failures
             else t("gateway.kanban.ping.kept_failing"))
    last = _clip(ev, "error", "gateway.kanban.ping.last_error", 160)
    return t("gateway.kanban.ping.gave_up", head=n.head, count=count, last=last, task_id=n.task_id), None, None


def _fmt_timed_out(ev, n) -> tuple:
    limit = int(_payload(ev, "limit_seconds") or 0)
    minutes = max(1, round(limit / 60)) if limit else 0
    span = t("gateway.kanban.ping.limit_minutes", minutes=minutes) if minutes else t("gateway.kanban.ping.limit_generic")
    return t("gateway.kanban.ping.timed_out", head=n.head, span=span), None, None


# archived / unblocked are claimed (so the cursor advances past them) but
# intentionally silent (no formatter), and excluded from _WAKE_KINDS so they
# never wake the creator.
_EVENT_FORMATTERS: dict[str, Callable[[Any, _KanbanNotification], tuple]] = {
    "completed": _fmt_completed,
    "blocked": lambda ev, n: (
        t("gateway.kanban.ping.blocked", head=n.head, reason=_clip(ev, "reason", "gateway.kanban.ping.reason_suffix", 160)),
        None, None,
    ),
    "gave_up": _fmt_gave_up,
    "crashed": lambda ev, n: (t("gateway.kanban.ping.crashed", head=n.head), None, None),
    "timed_out": _fmt_timed_out,
    "status": lambda ev, n: (t("gateway.kanban.ping.status", head=n.head, status=_payload(ev, "status") or ""), None, None),
    "review_requested": _fmt_review_requested,
    "changes_requested": _fmt_changes_requested,
    "block_loop_detected": _fmt_block_loop_detected,
}


# //// Neoffice — branded, French delivery of terminal kanban events.
# ////
# //// Upstream renders operator-facing pings ("[board] @compta Kanban 41 done — …",
# //// "🔄 Kanban 41 → running"). Our notify subscriptions do not point at an operator:
# //// they point at the END CUSTOMER's desk chat or WhatsApp thread, where NORA speaks as
# //// ONE assistant. A raw board id, an @assignee or the word "Kanban" leaking into that
# //// thread is a product defect — the webhook branding filter would strip those words
# //// anyway and leave a mangled sentence. So the formatters below replace upstream's,
# //// keeping upstream's exact contract: (message | None, wake_handoff, wake_review_detail).
# ////
# //// Silent kinds: `status`, `review_requested` and `changes_requested` are intermediate
# //// transitions between agents, not an outcome. Our subs are notify-only (no wake mode),
# //// so the reviewer's final `completed` is what the customer receives. RESTORE upstream's
# //// formatters for those three if we ever subscribe agent creators with delivery_mode wake.
# //// Neoffice — every pole delivers under ITS OWN name, derived, not re-listed.
# //// This table listed FOUR poles while the router knew six, so `analyse` and
# //// `projet` both delivered as "Le service — …" instead of their own name —
# //// measured on a real desk turn 16.09, and `analyse` had been doing it for
# //// months. A second hand-kept list of the poles is the defect: it is silent,
# //// it is customer-facing, and nothing fails when somebody adds a pole and
# //// forgets this line. So the labels are DERIVED from the router's own table,
# //// and the literal below is a complete fallback rather than the source.
# //// Neoffice — this table must MATCH POLE_LABELS["fr"] in gateway/nora_chat_router.py,
# //// which is the source of truth for what a customer is allowed to hear a pole called.
# //// It is duplicated here on purpose: _neoffice_head() imports POLE_LABELS lazily and
# //// best-effort, because a label is never worth failing a delivery for — so a literal
# //// has to survive a failed import. A duplicate kept by hand drifts, and this one had:
# //// `rh` read "RH" where the router says "Ressources Humaines" (found 20.09), so the
# //// day the import failed a customer got a different word for the same desk. The
# //// guard test asserts the two are equal; keep them in step or it goes red.
_NEOFFICE_DOMAINS = {
    "ventes": "Ventes",
    "compta": "Comptabilité",
    "support": "Support",
    "rh": "Ressources Humaines",
    "analyse": "Analyse",
    "projet": "Projets",
    "resto": "Restaurant",  # //// Neoffice — the restaurant pole (05.11) ////
}


# //// Neoffice — the pole's name in the language the answer is written in (#867). The router
# //// asks every worker « [Reply to the user in <Language>. …] » at the back of the task body;
# //// an English answer headed « ✅ Comptabilité — » read half French (dmis, 27.09).
_NEOFFICE_REPLY_LANGUAGE_RE = re.compile(r"\[Reply to the user in (French|German|Italian|English)\b")
_NEOFFICE_LANGUAGE_CODES = {"French": "fr", "German": "de", "Italian": "it", "English": "en"}


def _neoffice_task_language(n: "_KanbanNotification") -> str:
    """The language the router told this task's worker to answer in; French when it said none."""
    body = (getattr(n.task, "body", "") or "") if n.task else ""
    m = _NEOFFICE_REPLY_LANGUAGE_RE.search(body)
    return _NEOFFICE_LANGUAGE_CODES.get(m.group(1), "fr") if m else "fr"
# //// END Neoffice ////


def _neoffice_head(n: "_KanbanNotification") -> str:
    """The pole name the customer knows, never the board/assignee/task id."""
    who = (getattr(n.task, "assignee", "") or "") if n.task else ""
    # //// Neoffice — deferred and best-effort, like the note_nora_reply import
    # //// below: a label is never worth failing a delivery for. The fallback
    # //// above is complete, so a broken import costs the router's wording, not
    # //// a pole's name.
    try:
        from gateway.nora_chat_router import POLE_LABELS

        label = (POLE_LABELS.get(_neoffice_task_language(n)) or {}).get(who) or (POLE_LABELS.get("fr") or {}).get(who)
        if label:
            return label
    except Exception:
        pass
    return _NEOFFICE_DOMAINS.get(who, "Le service")


def _neoffice_fmt_completed(ev, n) -> tuple:
    """Deliver the worker's FULL handoff, not the event's first-line preview.

    The completed-event payload ``summary`` is the first line only (kanban_db caps it for
    the dashboard), so a multi-line answer — a dunning list, say — reached the customer as
    just its header (reported 2026-06-19). The full handoff lives on ``task_runs.summary``
    and was fetched by the collector while the connection was open, then carried here as
    ``full_summary``. Falls back to ``task.result``, then upstream's payload preview.
    """
    full = n.d.get("full_summary")
    if not full and n.task and n.task.result:
        full = n.task.result
    if not full:
        payload_summary = _payload(ev, "summary")
        if payload_summary:
            full = str(payload_summary)
    # //// Neoffice — a worker that read this header in the conversation film wrote it back at the
    # //// top of its handoff, and the person read it twice (osiris, 10.10): the repeat is dropped.
    # //// Neoffice — the head says which desk answers, no more (05.11, #2285): « ✅ Ventes — <the person's own message> » put a check
    # //// mark on turns that changed nothing and repeated what the person had just written. The line stays on its own: the voice
    # //// console drops it before reading aloud and reads the desk in it (nora_console _spokenAnswer, _answerPole). The old
    # //// head is only the fallback of a worker that left no summary, where it is all there is to say.
    label = _neoffice_head(n)
    head = f"{label} —"
    old_head = f"✅ {label} — {n.title}"
    if full:
        body = full.strip()
        # //// Neoffice — the head a worker copied from the film, in its old form or this one. ////
        while body.startswith(old_head) or body.startswith(head + "\n") or body.startswith(head + " "):
            body = body[len(old_head if body.startswith(old_head) else head):].lstrip()
        full = body
    # //// Neoffice — no summary: the old head is all there is to say. ////
    if not full:
        head = old_head
    handoff = f"\n{full.strip()[:3500]}" if full else ""
    # //// END Neoffice ////
    # Upstream #70752: the wake turn carries the first line only (their cap), so a woken
    # creator does not re-decompose work that already exists. The customer message above
    # stays full length; the wake prompt is internal.
    wake_handoff = _first_line(full, 200) if full else None
    # //// Neoffice — the header is built once, above, so that its repeat can be dropped.
    return f"{head}{handoff}", wake_handoff, None


# //// Neoffice — a pole that lacks the tool writes why for the board (tool names, « this pole »): the person reads none of
# //// it (#4125). The request is first handed to another pole (_KanbanNotification._neoffice_handed_over); this sentence
# //// is what is left when no other pole can take it.
_NEOFFICE_CANNOT = {
    "fr": "Je n'arrive pas encore à faire cette demande moi-même : faites-la directement dans Neoffice.",
    "de": "Diese Anfrage kann ich noch nicht selbst ausführen: Bitte erledigen Sie sie direkt in Neoffice.",
    "it": "Non riesco ancora a eseguire questa richiesta: può farlo direttamente in Neoffice.",
    "en": "I can't do this one myself yet: you can do it directly in Neoffice.",
}


def _neoffice_cannot(n) -> tuple:
    return _NEOFFICE_CANNOT[_neoffice_task_language(n)], None, None
# //// END Neoffice ////


def _neoffice_fmt_blocked(ev, n) -> tuple:
    """Strip speculative account proposals before the reason reaches the customer."""
    if _payload(ev, "kind") == "capability":  # //// Neoffice — never the pole's own words, see _NEOFFICE_CANNOT (#4125) ////
        return _neoffice_cannot(n)
    from gateway.kanban_watchers import _safe_accounting_block_reason

    reason = ""
    raw = _payload(ev, "reason")
    if raw:
        safe = _safe_accounting_block_reason(
            str(raw),
            assignee=(getattr(n.task, "assignee", "") or "") if n.task else "",
            title=n.title,
            body=(getattr(n.task, "body", "") or "") if n.task else "",
        )
        reason = f" : {safe}"
    return f"✋ {_neoffice_head(n)}{reason}", None, None


def _neoffice_fmt_gave_up(ev, n) -> tuple:
    """`gave_up` is BOTH an internal recovery signal and the end of a request.

    A tripped circuit breaker (three crashed runs) sets the task to ``blocked`` and emits
    ``gave_up``: that is the end of the customer's request and must be spoken. The same
    event also rides on top of a worker's real outcome, where it must stay silent. The
    rule lives in ``_gave_up_delivery`` — subtle enough that it was wrong once and left
    the desk silent after "je transmets votre demande" (#246).
    """
    from gateway.kanban_watchers import _gave_up_delivery

    kind = _gave_up_delivery(
        (getattr(n.task, "status", "") or "") if n.task else "",
        (getattr(n.task, "result", "") or "") if n.task else "",
        ev.payload,
    )
    if not kind:
        return None, None, None
    head = _neoffice_head(n)
    if kind == "breaker":
        return (f"✋ {head} — je n'ai pas pu traiter votre demande : incident technique "
                f"répété. Pouvez-vous la renvoyer ?"), None, None
    return (f"✋ {head} — je n'ai pas pu aboutir sur cette demande. "
            f"Pouvez-vous la reformuler ?"), None, None


def _neoffice_payload_text(ev, key: str, limit: int) -> str:
    """A payload value as plain text, cut at ``limit``; "" when absent.

    Not upstream's ``_clip``: since v0.21.6 its third argument is an i18n catalog KEY rendered
    with ``{value}``, and our French templates passed there came out verbatim, braces included:
    « … (bloquée {} fois pour la même raison) : {} » (found by upstream's own test, 08.10)."""
    value = _payload(ev, key)
    return str(value)[:limit] if value else ""


def _neoffice_fmt_block_loop(ev, n) -> tuple:
    """Upstream pings "🛑 … routed to TRIAGE"; without it a task stalls in triage SILENTLY, so we
    keep the alert but say it as Nora: no board id, no "Kanban", French, vouvoiement.

    Upstream's distinction (#111125) is kept: only a block typed ``needs_input`` carries a
    question for the person, so only that one asks for a decision and shows its reason. A
    repeated technical block is announced without asking anything, and its technical reason
    stays out of the chat (it was « … j'ai besoin de votre décision » for every block)."""
    if _payload(ev, "kind") == "capability":  # //// Neoffice — the second pole could not either (#4125) ////
        return _neoffice_cannot(n)
    head = _neoffice_head(n)
    recurrences = _neoffice_payload_text(ev, "recurrences", 200)
    times = f" (bloquée {recurrences} fois pour la même raison)" if recurrences else ""
    if _payload(ev, "kind") == "needs_input":
        # //// Neoffice — the reason IS the question to the person (05.11): at 160 characters it ended mid-word (« … omble cheval »).
        reason = _neoffice_payload_text(ev, "reason", 3500)
        return (f"🛑 {head} — j'ai besoin de votre décision pour continuer{times}"
                + (f" : {reason}" if reason else "")), None, None
    return f"🛑 {head} — je bute sur cette demande{times} ; je la signale pour qu'elle soit reprise.", None, None


# //// Neoffice — the branded formatters speak only to NORA's customer chats (08.10).
# //// Every subscription NORA creates is on the webhook platform (desk Quick Chat, WhatsApp
# //// through the router), and that is where a raw board id or an English operator ping would
# //// reach a customer. Any other platform keeps upstream's operator pings, wake handoff and
# //// review wording untouched: replacing them for every platform broke 17 upstream tests
# //// for no customer of ours. Upstream's formatters are kept and called for those platforms.
_NEOFFICE_UPSTREAM_FORMATTERS = dict(_EVENT_FORMATTERS)


def _neoffice_customer_chat(n) -> bool:
    return getattr(n, "platform_str", "") == "webhook"


def _neoffice_silent(ev, n) -> tuple:
    return None, None, None


def _neoffice_for_customer_chats(kind: str, ours):
    def formatter(ev, n) -> tuple:
        if _neoffice_customer_chat(n):
            return ours(ev, n)
        upstream = _NEOFFICE_UPSTREAM_FORMATTERS.get(kind)
        return upstream(ev, n) if upstream is not None else (None, None, None)

    return formatter


for _kind, _ours in {
    "completed": _neoffice_fmt_completed,
    "blocked": _neoffice_fmt_blocked,
    "gave_up": _neoffice_fmt_gave_up,
    "crashed": lambda ev, n: (f"✋ {_neoffice_head(n)} — incident technique, je réessaie.", None, None),
    "timed_out": lambda ev, n: (
        f"⏱ {_neoffice_head(n)} — la demande a pris trop de temps, je réessaie.", None, None),
    "block_loop_detected": _neoffice_fmt_block_loop,
    # Intermediate transitions between agents, silent for a customer (see above).
    "status": _neoffice_silent,
    "review_requested": _neoffice_silent,
    "changes_requested": _neoffice_silent,
}.items():
    _EVENT_FORMATTERS[_kind] = _neoffice_for_customer_chats(_kind, _ours)
# //// END Neoffice ////


# --- Delivery of one claimed batch (one subscription, N events) ---


class _KanbanNotification:
    """Deliver one subscription's claimed events, then settle the cursor.

    Both legs of notify+wake must succeed before settling. Sent pings have a
    separate durable checkpoint so wake retries do not resend them. Admission
    is at-least-once queueing, not an execution or final-response receipt.
    """

    def __init__(self, runner: Any, d: dict, *, platform_cls: Any, sub_fail_counts: dict) -> None:
        self.runner = runner
        self.d = d
        self.platform_cls = platform_cls
        self.sub_fail_counts = sub_fail_counts
        self.sub = sub = d["sub"]
        self.task = task = d["task"]
        self.board_slug = d.get("board")
        self.platform_str = (sub["platform"] or "").lower()
        self.task_id = sub["task_id"]
        self.sub_profile = sub.get("notifier_profile") or ""
        self.title = (task.title if task else sub["task_id"])[:120]
        self.board_tag = t("gateway.kanban.ping.board_tag", board=self.board_slug) if self.board_slug else ""
        # Attribute the ping to the worker that did the work.
        tag = t("gateway.kanban.ping.assignee_tag", assignee=task.assignee) if task and task.assignee else ""
        self.head = t("gateway.kanban.ping.head", board_tag=self.board_tag, assignee_tag=tag, task_id=self.task_id)
        # The wake self-post path needs the key even when every event was skipped.
        self.sub_key = (sub["task_id"], sub["platform"], sub["chat_id"], sub.get("thread_id") or "")
        mode = sub.get("delivery_mode") or "notify"
        self.wake_agent = mode in ("notify+wake", "wake")
        self.send_passive = mode != "wake"
        # Worker handoff carried into the synthetic wake turn so the woken
        # creator doesn't re-decompose work already on the board.
        self.wake_handoff = self.wake_review_detail = self.session_key = self.synth = ""
        self.plat: Any = None
        self.adapter: Any = None
        self.is_push_adapter = True
        self.wake_kinds: set = set()

    # -- cursor / subscription ops (blocking, run in a fresh-context thread) --

    async def rewind(self) -> None:
        await _to_thread_process_service(
            self.runner._kanban_rewind, self.sub, self.d["cursor"], self.d.get("old_cursor", 0), self.board_slug,
        )

    async def advance(self) -> None:
        await _to_thread_process_service(self.runner._kanban_advance, self.sub, self.d["cursor"], self.board_slug)

    async def unsub(self) -> None:
        await _to_thread_process_service(self.runner._kanban_unsub, self.sub, self.board_slug)

    def clear_failures(self) -> None:
        self.sub_fail_counts.pop(self.sub_key, None)

    async def delivery_failed(self, fmt: str, prefix: tuple, drop_fmt: str, exc: Exception, exc_info: bool) -> None:
        """Bump the failure counter; drop the sub past the limit, else rewind the claim so the next tick retries."""
        fails = self.sub_fail_counts.get(self.sub_key, 0) + 1
        self.sub_fail_counts[self.sub_key] = fails
        logger.warning(fmt, *prefix, fails, MAX_SEND_FAILURES, exc, exc_info=exc_info)
        if fails >= MAX_SEND_FAILURES:
            logger.warning(drop_fmt, self.task_id, self.platform_str, fails)
            await self.unsub()
            self.clear_failures()
        else:
            await self.rewind()

    async def _wake_failed(self, fmt: str, exc: Exception) -> None:
        drop_fmt = "kanban notifier: dropping subscription %s on %s after %d consecutive wake failures"
        await self.delivery_failed(fmt, (self.task_id,), drop_fmt, exc, True)

    # -- formatting --

    def format_event(self, ev: Any) -> Optional[str]:
        """Render one event; accumulates wake handoff/review detail. None → silent kind."""
        formatter = _EVENT_FORMATTERS.get(ev.kind)
        if formatter is None:
            return None
        msg, handoff, review_detail = formatter(ev, self)
        if handoff is not None:
            self.wake_handoff = handoff
        if review_detail is not None:
            self.wake_review_detail = review_detail
        return msg

    def build_wake_text(self) -> None:
        """Set ``wake_kinds`` / ``session_key`` / ``synth`` for the wake paths."""
        task, sub = self.task, self.sub
        self.wake_kinds = {ev.kind for ev in self.d["events"] if ev.kind in _WAKE_KINDS} if self.wake_agent else set()
        self.wake_diagnostic = all(diagnostic_event(ev) for ev in self.d["events"] if ev.kind in self.wake_kinds)
        if not self.wake_kinds:
            return
        if self.is_push_adapter:
            self.session_key = getattr(task, "session_id", None) or ""
        else:
            # Non-push wakes target sub["chat_id"] (the raw session id the
            # subscriber registered). task.session_id may be a WORKER session
            # for child tasks; use it only for legacy rows.
            self.session_key = sub["chat_id"] or getattr(task, "session_id", None) or ""
        # i18n keys: gateway.kanban.wake.<kind> for each _WAKE_KINDS entry.
        _parts = [t(f"gateway.kanban.wake.{k}") for k in _WAKE_KINDS if k in self.wake_kinds]
        _status = t("gateway.kanban.wake.status_joiner").join(_parts) or t("gateway.kanban.wake.status_default")
        synth = t(
            "gateway.kanban.wake.message",
            task_id=sub["task_id"], status=_status, title=self.title,
            assignee=task.assignee if task else "", board=self.board_slug,
        )
        # Label as an automatic notification and carry the handoff so the
        # creator inspects the board instead of re-decomposing.
        if self.wake_handoff:
            synth += "\n" + t("gateway.kanban.wake.handoff", summary=self.wake_handoff)
        if self.wake_review_detail:
            synth += "\n" + t("gateway.kanban.wake.review_detail", reason=self.wake_review_detail)
        self.synth = synth + "\n\n" + t("gateway.kanban.wake.guidance")

    def _log_woke(self) -> None:
        logger.info("kanban notifier: woke agent for %s on %s/%s profile=%s events=%s",
                    self.task_id, self.platform_str, self.sub["chat_id"], self.sub_profile or "default", self.wake_kinds)

    def _served_wake_profile(self) -> Optional[str]:
        """The subscription's profile when THIS gateway is a multiplexer serving it, else ``None``.

        ``None`` keeps the historical path: a standalone ``hermes -p <name>`` gateway owns its own
        listener and key, so its api_server wakes keep using the HTTP self-post.
        """
        if not self.sub_profile:
            return None
        if not getattr(getattr(self.runner, "config", None), "multiplex_profiles", False):
            return None
        return self.sub_profile

    def _owner_scope(self):
        """Runtime scope of the subscription's profile under multiplex, else a no-op context."""
        runner = self.runner
        served_profile = self._served_wake_profile()
        if not served_profile:
            return contextlib.nullcontext()
        from gateway.run import _async_profile_runtime_scope
        from gateway.session import SessionSource
        source = SessionSource(platform=self.plat, chat_id=self.sub["chat_id"], profile=served_profile)
        return _async_profile_runtime_scope(runner._resolve_profile_home_for_source(source))

    async def wake(self) -> None:
        """Wake the creator session (raises on failure): push adapters get a full SessionSource, non-push a raw self-post."""
        from gateway.wake import deliver_wake
        sub = self.sub
        if not self.is_push_adapter:
            # A served profile's raw-session wake runs in THAT profile's scope, in-process: the
            # shared listener's /p/<profile>/ self-post would need the profile's own
            # API_SERVER_KEY, which a route-only profile legitimately does not have, and an
            # unprefixed self-post would resume the session in the DEFAULT profile's store.
            async with self._owner_scope():
                await deliver_wake(self.adapter, text=self.synth, session_id=self.session_key,
                                   profile=self._served_wake_profile(),
                                   notification_category="diagnostic" if self.wake_diagnostic else "result")
            self._log_woke()
            return
        from gateway.session import SessionSource
        # Rebuild the creator's real session scope from the persisted chat_type:
        # build_session_key() keys DMs differently from group/thread, so a
        # hardcoded "group" mis-routed DM/thread creators into a fresh session.
        # Legacy rows may carry chat_type in delivery_metadata; last resort is
        # "group". A mismatch only degrades to a fresh session.
        # Legacy rows written before the column existed may still carry chat_type in delivery_metadata
        # (#60600 rows) — fall back to that, then to "group" (the historical default that suits the
        # dashboard/group flows). handle_message() get_or_create_session's the target, so a mismatch only
        # ever degrades to a fresh session, never an exception.
        _delivery_meta = sub.get("delivery_metadata") or {}
        _chat_type = str(sub.get("chat_type") or _delivery_meta.get("chat_type") or "").strip()
        _source = SessionSource(
            platform=self.plat, chat_id=sub["chat_id"], chat_type=_chat_type or "group",
            thread_id=sub.get("thread_id") or None, user_id=sub.get("user_id"), user_id_alt=sub.get("user_id_alt"),
            profile=self.sub_profile or None, scope_id=_wake_scope_id(self.adapter, sub),
            parent_chat_id=_delivery_meta.get("parent_chat_id"),
        )
        _source._transport_adapter_ref = weakref.ref(self.adapter)
        from gateway.run import _async_profile_runtime_scope
        if self.sub_profile and getattr(getattr(self.runner, "config", None), "multiplex_profiles", False):
            from hermes_cli.profiles import profile_exists
            if not profile_exists(self.sub_profile):
                raise RuntimeError(f"Kanban wake profile {self.sub_profile!r} no longer exists")
        async with _async_profile_runtime_scope(self.runner._resolve_profile_home_for_source(_source)):
            await deliver_wake(self.adapter, text=self.synth, session_id=self.session_key, source=_source,
                               notification_category="diagnostic" if self.wake_diagnostic else "result")
        self._log_woke()

    async def _send_event(self, ev: Any, msg: str) -> bool:
        """Send one text ping; raises on adapter exception or SendResult(success=False)."""
        from gateway.warning_notifications import present_notification
        sub, adapter = self.sub, self.adapter
        delivery_metadata = sub.get("delivery_metadata")
        metadata: dict[str, Any] = dict(delivery_metadata) if isinstance(delivery_metadata, dict) else {}
        if sub.get("thread_id") and not metadata.get("thread_id"):
            metadata["thread_id"] = sub["thread_id"]
        # //// Neoffice — the result of a request the person stopped (#1568) is not delivered, nor kept in the
        # //// conversation's film: a worker that finished just as the stop came must not speak for it.
        if metadata.get("neoffice_request_id"):
            from gateway.nora_chat_router import request_cancelled
            if request_cancelled(metadata["neoffice_request_id"]):
                logger.info("kanban notifier: %s event of %s not delivered, its request was stopped",
                            ev.kind, self.task_id)
                return False
        # //// END Neoffice ////
        # //// Neoffice — a question about a desk's question is answered, then the desk's question is asked again (09.11,
        # //// #2376). The router names it in the subscription (nora_chat_router, neoffice_ask_again): asked « what would a
        # //// new project bring me? », the jobs pole answered for the customer and stopped, twice out of twice, and the
        # //// person was left without the question still waiting on them. An answer that asks something itself is left alone.
        if ev.kind == "completed" and metadata.get("neoffice_ask_again") and not re.search(r"\?(?:\s|$)", msg or ""):
            msg = f"{msg.rstrip()}\n\n{metadata['neoffice_ask_again']}"
        # //// END Neoffice ////
        _send_res = None
        async def send_ping():
            nonlocal _send_res
            _send_res = await adapter.send(sub["chat_id"], msg, metadata=metadata)
        if not await present_notification(send_ping, platform=self.platform_str, diagnostic=diagnostic_event(ev)):
            return False
        # SendResult(success=False) without an exception is a FAILED delivery
        # (else the event is lost); None / non-SendResult keeps the
        # "no exception == delivered" contract.
        if getattr(_send_res, "success", True) is False:
            # //// Neoffice — see _DeadRecipient (#625).
            if self.platform_str == "webhook" and getattr(_send_res, "error_kind", None) == "not_found":
                raise _DeadRecipient(getattr(_send_res, "error", None) or "dead recipient")
            # //// END Neoffice ////
            raise RuntimeError(f"adapter send() reported failure: {getattr(_send_res, 'error', None) or 'unknown error'}")
        logger.debug("kanban notifier: delivered %s event for %s to %s/%s on board %s",
                     ev.kind, self.task_id, self.platform_str, sub["chat_id"], self.board_slug)
        # //// Neoffice — record the delivered worker result in the conversation film (the
        # //// router keeps it in this same process), so the customer's NEXT turn ("par
        # //// email", "oui envoie") reaches a worker that knows what NORA just proposed.
        # //// Best-effort: the film is an optimisation, never a delivery blocker.
        if ev.kind == "completed" and metadata.get("conversation_id"):
            try:
                from gateway.nora_chat_router import note_nora_reply
                note_nora_reply(metadata["conversation_id"], msg)
            except Exception:
                pass
        # //// END Neoffice ////
        # Upload artifact paths from the handoff payload / legacy result as
        # native files. Both handoff kinds stage files for exactly this: a
        # review-bound card's files exist precisely so the human sees them at
        # handoff time. Retry exposure matches ``completed`` (the sub cursor is
        # rewound only when a send failed).
        if ev.kind in ("completed", "review_requested"):
            try:
                await self.runner._deliver_kanban_artifacts(
                    adapter=adapter, chat_id=sub["chat_id"], metadata=metadata,
                    event_payload=getattr(ev, "payload", None), task=self.task,
                )
            except Exception as art_exc:
                logger.debug("kanban notifier: artifact delivery for %s failed: %s", self.task_id, art_exc)
        return True

    # //// Neoffice — added method, see gateway/neoffice_hand_back (#4125).
    async def _neoffice_handed_over(self, ev: Any) -> bool:
        if not _neoffice_customer_chat(self) or ev.kind != "blocked" or _payload(ev, "kind") != "capability":
            return False
        from gateway import neoffice_hand_back

        try:
            if not await asyncio.to_thread(neoffice_hand_back.hand_over, self.task_id, self.board_slug, self.sub):
                return False
        except Exception as exc:  # noqa: BLE001 — the person is then told plainly by the formatter
            logger.warning("kanban notifier: hand over of %s failed: %s", self.task_id, exc)
            return False
        try:  # a rewound batch must not say « I cannot » of a block already handed on
            await _to_thread_process_service(partial(
                self.runner._kanban_sub_op, self.board_slug, "record_notify_ping", self.sub, event_id=ev.id,
            ))
        except Exception as exc:  # noqa: BLE001
            logger.warning("kanban notifier: hand over of %s not recorded: %s", self.task_id, exc)
        return True
    # //// END Neoffice ////

    async def _send_pings(self) -> bool:
        """Send every text ping; False when a send failed (claim already rewound/dropped)."""
        for ev in self.d["events"]:
            # //// Neoffice — a pole without the tool hands the request on, once; the person reads nothing of it (#4125)
            if ev.id > self.sub.get("last_ping_event_id", 0) and await self._neoffice_handed_over(ev):
                continue
            # //// END Neoffice ////
            msg = self.format_event(ev)
            if msg is None:
                continue
            # Non-push adapters (api_server) always report SendResult(success=False)
            # from send(); treating that as failure would drop the sub forever and
            # make the wake path unreachable. Skip the doomed send; the self-post
            # IS the delivery and resolves the failure counter.
            if not self.is_push_adapter and self.wake_agent:
                logger.debug(
                    "kanban notifier: adapter %s has no push channel; skipping text ping for %s, relying "
                    "on wake self-post instead", self.platform_str, self.task_id,
                )
                continue
            if not self.send_passive:
                # Wake-only: the wake path is the sole delivery and resolves the counter.
                continue
            if ev.id <= self.sub.get("last_ping_event_id", 0):
                continue
            try:
                if await self._send_event(ev, msg) is False:
                    continue
                await _to_thread_process_service(partial(
                    self.runner._kanban_sub_op, self.board_slug, "record_notify_ping", self.sub,
                    event_id=ev.id,
                ))
                self.clear_failures()
            except Exception as exc:
                # //// Neoffice — see _DeadRecipient (#625).
                if isinstance(exc, _DeadRecipient):
                    logger.warning("kanban notifier: dropping subscription %s on %s at once: %s",
                                   self.task_id, self.platform_str, exc)
                    await self.unsub()
                    self.clear_failures()
                    return False
                # //// END Neoffice ////
                await self.delivery_failed(
                    "kanban notifier: send failed for %s on %s (attempt %d/%d): %s", (self.task_id, self.platform_str),
                    "kanban notifier: dropping subscription %s on %s after %d consecutive send failures", exc, False,
                )
                return False
        return True

    async def deliver(self) -> None:
        try:
            self.plat = self.platform_cls(self.platform_str)
        except ValueError:
            await self.advance()
            return
        # Recheck the exact route after claiming: config/adapters can change between ticks. The
        # recheck reads the served profile's session store for a stateless destination, so it runs
        # off the event loop (the claim path already collects in a worker thread).
        adapter = await asyncio.to_thread(
            _adapter_for_subscription, self.runner, self.plat, self.sub, self.sub_profile or None)
        if adapter is None:
            logger.debug("kanban notifier: adapter %s disconnected before delivery for %s; rewinding claim",
                         self.platform_str, self.task_id)
            await self.rewind()
            return
        self.adapter = adapter
        from gateway.wake import adapter_supports_push
        self.is_push_adapter = adapter_supports_push(adapter)

        # Pings, artifact uploads (media policy) and the wake text (display.language) all read the
        # SUBSCRIBER profile's config; the notifier thread itself runs in the launch profile's scope.
        async with self._owner_scope():
            if not await self._send_pings():
                return
            # All text pings delivered (or skipped for non-push / wake-only).
            original_events = self.d["events"]
            from gateway.warning_notifications import warning_notifications_enabled
            split = not warning_notifications_enabled(self.platform_str)
            wake_groups = ([original_events] if not split else [
                [ev for ev in original_events if diagnostic_event(ev)],
                [ev for ev in original_events if not diagnostic_event(ev)],
            ])
            wake_payloads = []
            for events in wake_groups:
                if not events:
                    continue
                self.d = {**self.d, "events": events}
                self.wake_handoff = self.wake_review_detail = ""
                for ev in events:
                    self.format_event(ev)
                self.build_wake_text()
                if self.wake_kinds:
                    wake_payloads.append((self.synth, self.wake_diagnostic, self.wake_kinds))
            self.d = {**self.d, "events": original_events}
        is_push = self.is_push_adapter
        from gateway.wake import WakeNotAccepted

        # A requested wake is required even when its passive ping already landed.
        if wake_payloads:
            try:
                for self.synth, self.wake_diagnostic, self.wake_kinds in wake_payloads:
                    await self.wake()
                self.clear_failures()
            except WakeNotAccepted:
                # Startup / full queue is not a dead destination. Keep the durable
                # subscription alive regardless of how long admission takes.
                await self.rewind()
                return
            except Exception as _wk_err:
                await self._wake_failed(
                    "kanban notifier: wake-only delivery failed for %s (attempt %d/%d): %s" if is_push
                    else "kanban notifier: wake self-post failed for %s (attempt %d/%d): %s",
                    _wk_err,
                )
                return

        # Delivery complete: advance the cursor (the dedup mechanism).
        await self.advance()
        if not is_push:
            self.clear_failures()
        # Unsubscribe only on archive; ``done`` is reversible.
        if self.task and self.task.status == "archived":
            await self.unsub()
