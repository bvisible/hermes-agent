# //// Neoffice — added file (no upstream equivalent): a pole without the tool hands the request on, once.
"""A pole that cannot do a request for want of a tool blocks its task with `kind = capability`. The reason it writes is
for the board (« none of my tools … this pole ») and reached the person as written (maintenance#4125, 16.12.2026).
Here the task goes to another pole instead, chosen by the classifier with the reason and the pole the thread was on;
the person reads nothing until that pole answers. A second capability block is not handed on: the notifier then says it
plainly, see kanban_watchers_notifier.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Callable, Optional

from gateway.neoffice_scope import with_launch_profile_secrets
from hermes_cli import kanban_db, kanban_db_connect

logger = logging.getLogger(__name__)

HANDED_BY = "nora-hand-back"  # the author of the comment that marks a task already handed over once


def _call_llm() -> Callable[..., Any]:
    from agent.auxiliary_client import call_llm

    return call_llm


def _blocked_reason(conn, task_id: str) -> str:
    row = conn.execute(
        "SELECT summary FROM task_runs WHERE task_id = ? AND outcome = 'blocked' ORDER BY id DESC LIMIT 1", (task_id,)
    ).fetchone()
    return " ".join(str((row[0] if row else "") or "").split())


def _other_pole(router, failed: str, thread: str, message: str, reason: str, call_llm_fn) -> Optional[str]:
    """The classifier's pole for this request without the one that could not; the thread's pole when it names none."""
    thread = thread if thread in router.POLES and thread != failed else ""
    note = (f"[Le pôle « {failed} » n'a pas l'outil pour cette demande (« {reason[:300]} »). Réponds par un autre pôle "
            f"que « {failed} », jamais 'direct'." + (f" La conversation parlait au pôle « {thread} »." if thread else "") + "]")
    chosen = router.classify(message, call_llm_fn=call_llm_fn, main_runtime=None, exclude_direct=True, exclude_reason=note)
    return chosen if chosen in router.POLES and chosen != failed else thread or None


@with_launch_profile_secrets  # the classifier is a model call made outside any turn, as route_chat_message's is
def hand_over(task_id: str, board: Optional[str], sub: dict,
              call_llm_fn: Optional[Callable[..., Any]] = None) -> Optional[str]:
    """The pole the blocked task now goes to, or None when it stays as it is."""
    from gateway import nora_chat_router as router, nora_skill_preload

    meta = sub.get("delivery_metadata") or {}
    with kanban_db.pin_first_board_resolution():  # the subscription's board slug, resolved as the notifier tick does
        conn = kanban_db_connect.connect(board=board)
    try:
        task = kanban_db.get_task(conn, task_id)
        if task is None or task.status != "blocked" or task.block_kind != "capability" or task.assignee not in router.POLES:
            return None
        if any(comment.author == HANDED_BY for comment in kanban_db.list_comments(conn, task_id)):
            return None
        failed, reason = task.assignee, _blocked_reason(conn, task_id)
        message = str(meta.get("neoffice_message") or task.title or "")
        pole = _other_pole(router, failed, str(meta.get("neoffice_thread_pole") or ""), message, reason,
                           call_llm_fn or _call_llm())
        if not pole:
            return None
        kanban_db.add_comment(conn, task_id, HANDED_BY,
                              f"The {failed} pole could not do this: {reason}\nHanded over to the {pole} pole.")
        # The skill preloaded for the first pole does not exist for the second one.
        skills = nora_skill_preload.choose(pole, message)
        with kanban_db_connect.write_txn(conn):
            conn.execute("UPDATE tasks SET skills = ? WHERE id = ?", (json.dumps(skills) if skills else None, task_id))
        if not (kanban_db.reassign_task(conn, task_id, pole) and kanban_db.unblock_task(conn, task_id)):
            return None
    finally:
        conn.close()
    cid = str(meta.get("conversation_id") or "")
    if cid:  # the next message of the thread follows the pole that now works on it
        router._LAST_ROUTE[cid] = {**(router._LAST_ROUTE.get(cid) or {"msg": message}), "pole": pole}
    try:
        from gateway.kanban_watchers import poke_kanban_dispatcher

        poke_kanban_dispatcher()
    except Exception:  # noqa: BLE001 — the dispatcher's next tick takes it
        pass
    logger.info("neoffice_hand_back: task %s, %s lacks the tool → %s", task_id, failed, pole)
    return pole
