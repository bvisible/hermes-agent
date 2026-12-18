# //// Neoffice — added file (no upstream equivalent): Nora's memory, read at the start of a turn (lot M3).
"""The ``nora`` memory provider: what Nora knows that fits the question, put before the model at the start of a turn.

Plan: vault ``NORA/37-memoire-nora-memory``, « M3 : Nora lit sa mémoire dans le tour », v5. Only our sync loads it:
``scripts/hermes-poc/apply_profiles.py`` writes ``memory.provider: nora`` at the root and in the accounting and HR poles,
on every instance (no site key). A profile that does not name it is untouched.

- THE PERSON. In a pole worker (``HERMES_KANBAN_TASK`` set), the one person every webhook sub of the card names
  (``hermes_cli.kanban_task_person.sole_person``). The rights of the worker's MCP calls follow the card's LATEST sub
  (``latest_sub``, read by tools/mcp_tool_handlers.py ``_kanban_task_user``), but a delegation or a link adds subs after a card
  ran: the latest sub alone would hand one person's memory to another. A card that several people follow gets no memory,
  only the fixed line ``SHARED_CARD`` (counted ``shared_task``), so that Nora can say why, and its « forget » is refused
  before it leaves (``shared_card_refusal``, asked by tools/mcp_tool_handlers.py: T-O5). At the root, the author of the
  turn as tools/mcp_tool_handlers.py ``_neoffice_stamp_bridge_user`` reads it (``HERMES_SESSION_USER_ID``), kept by the same
  rule (#1508). Never a bucket id nor ``uid:<n>``; without a person, no call (``no_person``).
- THE QUESTION. At the root, the unwrapped message ``prefetch`` receives. In a worker ``prefetch`` receives the whole card
  (skills, header, body), so the question is read from the card in ``kanban.db``: its title, which the router and
  scripts/nora-audit/compta_exam.py both write as the message cut at 200 characters (``_task_title``). A title of 200
  characters is the start of the message: the whole message is found in the card's body by that exact prefix, and cut
  before the reply directive the router appends (``REPLY_DIRECTIVE_MARK``, a text of our code, not a list of words).
- THE CALL. nora ``nora.api.recall.search`` (the one recall of nora, whose rights are the screen's) as the bridge account,
  naming the person (``bridge_user``): never as nobody, never as the service account. At the address
  and with the token the profile's generated Frappe MCP server uses: the ``env`` of its ``mcp_servers`` entry in
  ``$HERMES_HOME/config.yaml`` (``FRAPPE_URL``, ``SITE_CONFIG``), the token as the server's ``_token()`` reads it
  (``FRAPPE_TOKEN``, else ``nora_frappe_token``, else ``nora_collective_api_key`` of the ``SITE_CONFIG`` file). Nothing
  is written anywhere. Without an address or a token: no call, counted ``no_bridge``, one log line per process and home.
- ONE SECOND. The call runs in a thread that ``prefetch`` waits for 1.0 s; past that the turn starts without memory
  (``cut``), and the manager never reaches its own 8 s. The thread keeps the call until nora answers (6 s).
- ONE CALL IN FLIGHT PER PROCESS (``plugins.memory.nora.bound``): while the place is taken, ``prefetch`` returns "" at
  once (``busy``), and a tool waits for it a little.
- WHAT IT RETURNS: 2 000 characters at most: a fixed header line (160 at most), then at most 5 items, each with its
  layer, its text, its proof (route and chunk for the doctrine and the wiki, the rule's name, the date of a memory) and
  the label of a replaced fact.
- ``on_turn_start`` and ``sync_turn`` do nothing: the text ``on_turn_start`` receives is wrapped (a search on it would be
  wrong, or paid twice), and the raw turn is no longer captured (``nora_chat_log`` is read in the evening).
- THE TOOLS, at the root only (where the ``memory`` toolset is on; a worker has none): ``memory_search``,
  ``memory_remember`` and ``memory_forget``, each a call of nora's whitelist for the person (``frappe_memory_recall``,
  ``frappe_memory_remember``, ``frappe_memory_forget``). No tool of the model writes the company's memory.
- NO RECALL INDICATOR: ``recall_status`` stays None. The indicator is shown to the person, who is never told where an
  item comes from, and the measure grades the answers without knowing which arm gave them.
- THE LOG, per call: the outcome, milliseconds, cut or not, number of items, characters, the layers counted. Never a text.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import time
import urllib.request
from collections import Counter
from typing import Any, Optional

from agent.memory_provider import MemoryProvider, spawn_context_thread
from plugins.memory.nora import bound as _bound  # by its absolute name: one bound per process

logger = logging.getLogger(__name__)

PROVIDER_NAME = "nora"
READ_METHOD = "nora.api.recall.search"
WHITELIST = "nora.api.frappe_tools_whitelist"
ROOT_SERVER = "neoffice-frappe"  # the root's Frappe server (profiles.yaml: the monolith)
WIKI_SERVER = "neoffice-wiki"  # no FRAPPE_URL: never the bridge

# //// Neoffice — lot M3, window A (18.12.2026): the wait was 0.5 s; measured on osiris the recall answers in about 0.3 s
# //// when the box is idle but 3 of 30 reads were cut (10 %) while a model run held it, and a turn that starts without memory
# //// is a memory lost for that card. One second keeps the turn within the median-time criterion (before + 0.5 s) and lets a
# //// loaded box answer; the thread still holds the call until nora answers (CALL_TIMEOUT_S). To lower again once the layers
# //// are read in parallel and the first call is warm (step B of the same lot).
PREFETCH_WAIT_S = 1.0
CALL_TIMEOUT_S = 6.0
TOOL_TIMEOUT_S = 20.0
TOOL_GATE_WAIT_S = CALL_TIMEOUT_S + 1.0  # a prefetch in flight holds the place 6 s at most
TITLE_CUT = 200  # gateway/nora_chat_router.py _task_title: msg[:200]
READ_K = 5
SEARCH_K = 10
MAX_CHARS = 2000
HEADER_MAX = 160
ITEM_TEXT_MAX = 280

HEADER = (
    "Nora's memory for this question. Doctrine and wiki items: read the page (wiki_read) before concluding. "
    "Never tell the person where an item comes from."
)
SHARED_CARD = "shared card: no personal memory here"
# What a worker's « forget » answers on a card several people follow, or a card it cannot read (shared_card_refusal).
SHARED_CARD_REFUSAL = (
    "This request is followed by more than one person: Nora forgets a fact only for the one person who asks. "
    "Nothing was forgotten: say so, and that the person can ask it in her own conversation."
)
UNREAD_CARD_REFUSAL = "The card of this request could not be read: nothing was forgotten. Say so."

USAGE = (
    "Your memory: a turn may start with what Nora knows that fits the question (the person's own facts, the "
    "company's, the rules, the doctrine). Use it, and never tell the person where an item comes from. To look further, "
    "call memory_search. Call memory_remember only when the person asks you to remember something: it keeps it in "
    "their own memory, never the company's. Call memory_forget only when they ask you to forget an item that "
    "memory_search has just returned, with its ref."
)

SEARCH_SCHEMA = {
    "name": "memory_search",
    "description": (
        "Search what Nora knows for this person: their own facts, the company's, the learnt rules, the doctrine. "
        "Returns at most 10 items, each with its layer, text and ref."
    ),
    "parameters": {
        "type": "object",
        "properties": {"query": {"type": "string", "description": "What to look for, in the person's words."}},
        "required": ["query"],
    },
}
REMEMBER_SCHEMA = {
    "name": "memory_remember",
    "description": (
        "Keep one fact in the person's own memory. Only when the person asks you to remember it. "
        "It never goes to the company's memory."
    ),
    "parameters": {
        "type": "object",
        "properties": {"fact": {"type": "string", "description": "The fact, as one short sentence."}},
        "required": ["fact"],
    },
}
FORGET_SCHEMA = {
    "name": "memory_forget",
    "description": (
        "Mark as forgotten one item of the person's own memory that memory_search has just returned. Only when the "
        "person asks you to forget it. Nora keeps its text; the person can take it back on the memory screen."
    ),
    "parameters": {
        "type": "object",
        "properties": {"ref": {"type": "string", "description": "The item's ref name, as memory_search gave it."}},
        "required": ["ref"],
    },
}
TOOL_METHODS = {
    "memory_search": "frappe_memory_recall",
    "memory_remember": "frappe_memory_remember",
    "memory_forget": "frappe_memory_forget",
}


def _keep(raw: str) -> str:
    """The person a raw session id names, by the gateway's rule for ``bridge_user``, word for word (#1508:
    tools/mcp_tool_handlers.py ``_neoffice_stamp_bridge_user``; a test reads it there): an e-mail, or the Administrator."""
    return raw if (("@" in raw and not raw.startswith("webhook:")) or raw == "Administrator") else ""


def _in_worker() -> bool:
    """A pole worker: the dispatcher sets ``HERMES_KANBAN_TASK`` in the worker's process before its agent is built."""
    return bool((os.environ.get("HERMES_KANBAN_TASK") or "").strip())


def _board_candidates(home: str) -> list:
    """The kanban.db files a worker's home can see, in the order tools/mcp_tool_handlers.py ``_kanban_task_user`` tries them
    (a worker's home is <root>/profiles/<pole>)."""
    candidates, walk = [], os.path.abspath(home) if home else ""
    for _ in range(3):
        if not walk:
            break
        candidates.append(os.path.join(walk, "kanban.db"))
        candidates.append(os.path.join(walk, "kanban", "kanban.db"))
        walk = os.path.dirname(walk)
    return candidates


def _reply_directive_mark() -> str:
    """The start of the reply directive the router appends to a card's body; '' when the router cannot be read."""
    try:
        from gateway.nora_chat_router import REPLY_DIRECTIVE_MARK

        return str(REPLY_DIRECTIVE_MARK or "")
    except Exception:  # the question then stays the title
        return ""


def question_of_card(title: Optional[str], body: Optional[str]) -> str:
    """The message a card asks: its title, or, when the title is the message cut at 200 characters, the whole message
    read in the body from that exact prefix up to the reply directive."""
    title = (title or "").strip()
    if len(title) < TITLE_CUT:
        return title
    body = body or ""
    at = body.find(title)
    if at < 0:
        return title
    rest = body[at:]
    mark = _reply_directive_mark()
    if mark:
        end = rest.find(mark)
        if end >= 0:
            rest = rest[:end]
    return rest.strip() or title


def shared_card_refusal(home: Optional[str] = None) -> Optional[str]:
    """T-O5 (plan v5): what a worker answers instead of calling « forget » on a card several people follow,
    or None when the call may go.

    « Oublie ça » acts for ONE person. A worker's MCP call is stamped with the person of the card's LATEST sub
    (tools/mcp_tool_handlers.py ``_kanban_task_user``), and a delegation or a link adds subs: the latest one is not always the
    person who asked. tools/mcp_tool_handlers.py asks this before such a call leaves. A card several people follow forgets
    nothing; a card that cannot be read forgets nothing either (the tool writes: fail closed). Outside a worker, or on a
    card with no webhook sub (the call then names nobody, and nora refuses it), None."""
    task_id = (os.environ.get("HERMES_KANBAN_TASK") or "").strip()
    if not task_id:
        return None
    try:
        card = read_card(home if home is not None else (os.environ.get("HERMES_HOME") or ""), task_id)
    except Exception as exc:  # fail closed: the tool writes
        logger.warning("nora memory: the card of a forget could not be read (%s)", type(exc).__name__)
        return UNREAD_CARD_REFUSAL
    if card and card["people"] > 1:
        return SHARED_CARD_REFUSAL
    return None


def read_card(home: str, task_id: str) -> Optional[dict]:
    """What a worker's card says of its person and its question, read-only: ``{"person", "people", "question"}``.

    ``person`` is ``sole_person`` (the one person every webhook sub names, else ''); ``people`` is how many distinct
    people the subs name. None when no board this home sees holds a webhook sub of the card."""
    from hermes_cli.kanban_task_person import person_of_sub, sole_person

    for db_path in _board_candidates(home):
        if not os.path.exists(db_path):
            continue
        conn = sqlite3.connect("file:%s?mode=ro" % db_path, uri=True, timeout=2)
        try:
            subs = conn.execute(
                "SELECT chat_id, user_id FROM kanban_notify_subs WHERE task_id=? AND platform='webhook'",
                (task_id,),
            ).fetchall()
            if not subs:  # no webhook sub in this file: the next candidate, as the gateway does
                continue
            person = sole_person(conn, task_id)
            row = conn.execute("SELECT title, body FROM tasks WHERE id=?", (task_id,)).fetchone()
        finally:
            conn.close()
        people = {p for p in (person_of_sub(chat_id, user_id) for chat_id, user_id in subs) if p}
        return {
            "person": person,
            "people": len(people),
            "question": question_of_card(row[0], row[1]) if row else "",
        }
    return None


def read_bridge(home: str) -> Optional[tuple]:
    """``(url, token)`` the profile's generated Frappe MCP server uses, read from ``$HERMES_HOME/config.yaml`` and the
    ``SITE_CONFIG`` file it names; None when there is none, or when two Frappe servers of the profile disagree."""
    import yaml

    path = os.path.join(home or "", "config.yaml")
    if not home or not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as fh:
        config = yaml.safe_load(fh) or {}
    servers = config.get("mcp_servers") if isinstance(config, dict) else None
    if not isinstance(servers, dict):
        return None

    def env_of(name):
        entry = servers.get(name)
        env = entry.get("env") if isinstance(entry, dict) else None
        if not isinstance(env, dict):
            return None
        url = str(env.get("FRAPPE_URL") or "").strip()
        site = str(env.get("SITE_CONFIG") or "").strip()
        token = str(env.get("FRAPPE_TOKEN") or "").strip()
        if not url or not site or "${" in url or "${" in site:
            return None
        return url, site, token if (":" in token and "${" not in token) else ""

    if env_of(ROOT_SERVER):
        names = [ROOT_SERVER]
    else:
        names = sorted(
            n for n in servers if str(n).startswith("neoffice-") and n != WIKI_SERVER and env_of(n) is not None
        )
    found = {env_of(n) for n in names}
    if len(found) != 1:
        return None
    url, site, token = found.pop()
    if not token:
        try:
            with open(site, encoding="utf-8") as fh:
                site_config = json.load(fh)
        except (OSError, ValueError):
            return None
        token = str(site_config.get("nora_frappe_token") or site_config.get("nora_collective_api_key") or "")
        if ":" not in token:
            return None
    return url, token


def call_nora(url: str, token: str, method: str, body: dict, timeout: float) -> Any:
    """POST one whitelisted method of the instance, as the bridge account; its ``message``."""
    request = urllib.request.Request(
        f"{url.rstrip('/')}/api/method/{method}",
        data=json.dumps(body).encode("utf-8"),
        method="POST",
        headers={"Authorization": f"token {token}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8") or "{}")
    return payload.get("message") if isinstance(payload, dict) else None


def _proof(item: dict) -> str:
    ref = item.get("ref") if isinstance(item.get("ref"), dict) else {}
    if ref.get("route"):
        chunk = ref.get("chunk")
        return f"{ref['route']}#{chunk}" if chunk not in (None, "") else str(ref["route"])
    if item.get("layer") == "Rules" and ref.get("name"):
        return f"rule {ref['name']}"
    when = item.get("valid_from") or item.get("occurred_at")
    if when:
        return f"said {str(when)[:10]}" if item.get("layer") == "Memory" else str(when)[:10]
    return ""


def render(items: list) -> tuple:
    """``(block, layers)``: the header and at most 5 items, 2 000 characters at most; ``("", {})`` without an item."""
    lines, layers = [HEADER], Counter()
    for item in (items or [])[:READ_K]:
        if not isinstance(item, dict):
            continue
        layer = str(item.get("layer") or "")
        text = " ".join(str(item.get("text") or "").split())
        if not text:
            continue
        if len(text) > ITEM_TEXT_MAX:
            text = text[: ITEM_TEXT_MAX - 1].rstrip() + "…"
        proof = _proof(item)
        line = f"- [{layer}] {text}" + (f" ({proof})" if proof else "") + (" [replaced]" if item.get("replaced") else "")
        if len("\n".join(lines + [line])) > MAX_CHARS:
            break
        lines.append(line)
        layers[layer] += 1
    if len(lines) == 1:
        return "", {}
    return "\n".join(lines), dict(layers)


class NoraMemoryProvider(MemoryProvider):
    """Nora's memory read in the turn (module docstring). One instance per agent; no state of a profile at module level."""

    def __init__(self) -> None:
        self._home = ""
        self._bridge: Optional[tuple] = None
        self.counts: Counter = Counter()

    @property
    def name(self) -> str:
        return PROVIDER_NAME

    def is_available(self) -> bool:
        # No network, nothing to install: a missing bridge is counted per call (no_bridge), never a silent unavailability.
        return True

    def initialize(self, session_id: str, **kwargs) -> None:
        self._home = str(kwargs.get("hermes_home") or os.environ.get("HERMES_HOME") or "")

    def system_prompt_block(self) -> str:
        return "" if _in_worker() else USAGE

    def get_tool_schemas(self) -> list:
        return [] if _in_worker() else [SEARCH_SCHEMA, REMEMBER_SCHEMA, FORGET_SCHEMA]

    def on_turn_start(self, turn_number: int, message: str, **kwargs) -> None:
        return None

    def sync_turn(self, user_content: str, assistant_content: str, *, session_id: str = "", **kwargs) -> None:
        return None

    def shutdown(self) -> None:
        return None

    # -- the person, the question, the bridge ------------------------------------------------------------------------

    def _turn(self, query: str) -> tuple:
        """``(person, question, outcome)``: outcome '' when the call can go, else why it does not."""
        task_id = (os.environ.get("HERMES_KANBAN_TASK") or "").strip()
        if task_id:
            card = read_card(self._home, task_id)
            if not card:
                return "", "", "no_person"
            person = _keep(card["person"].strip())
            if not person:
                return "", "", "shared_task" if card["people"] > 1 else "no_person"
            return person, card["question"], ""
        from gateway.session_context import get_session_env

        person = _keep((get_session_env("HERMES_SESSION_USER_ID") or "").strip())
        if not person:
            return "", "", "no_person"
        return person, (query or "").strip(), ""

    def _bridge_or_none(self) -> Optional[tuple]:
        if self._bridge is None:
            try:
                self._bridge = read_bridge(self._home)
            except Exception as exc:  # an unreadable config is a missing bridge, never an error of the turn
                logger.warning("nora memory: the profile's config could not be read (%s)", type(exc).__name__)
                self._bridge = None
        if self._bridge is None:
            with _bound.NO_BRIDGE_LOCK:
                first = self._home not in _bound.NO_BRIDGE_SAID
                _bound.NO_BRIDGE_SAID.add(self._home)
            if first:
                logger.warning(
                    "nora memory: no address or token of nora in this profile's Frappe server (%s): no memory is read",
                    os.path.join(self._home or "?", "config.yaml"),
                )
        return self._bridge

    def _log(self, outcome: str, started: float, *, items: int = 0, chars: int = 0, layers=None) -> None:
        self.counts[outcome] += 1
        logger.info(
            "nora memory: %s",
            json.dumps(
                {
                    "outcome": outcome,
                    "ms": int((time.monotonic() - started) * 1000),
                    "cut": outcome == "cut",
                    "items": items,
                    "chars": chars,
                    "layers": dict(layers or {}),
                },
                sort_keys=True,
            ),
        )

    # -- the read of the turn ----------------------------------------------------------------------------------------

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        started = time.monotonic()
        try:
            person, question, outcome = self._turn(query)
        except Exception as exc:  # fail closed: no person read, no memory
            logger.warning("nora memory: the person of the turn could not be read (%s)", type(exc).__name__)
            person, question, outcome = "", "", "no_person"
        if outcome == "shared_task":
            self._log(outcome, started, chars=len(SHARED_CARD))
            return SHARED_CARD
        if outcome:
            self._log(outcome, started)
            return ""
        if not question:
            self._log("no_question", started)
            return ""
        bridge = self._bridge_or_none()
        if bridge is None:
            self._log("no_bridge", started)
            return ""
        if not _bound.GATE.acquire(blocking=False):
            self._log("busy", started)
            return ""
        url, token = bridge
        box: dict = {}

        def run() -> None:
            try:
                box["answer"] = call_nora(
                    url, token, READ_METHOD, {"question": question, "k": READ_K, "bridge_user": person}, CALL_TIMEOUT_S
                )
            except Exception as exc:  # counted below; the turn goes on without memory
                box["error"] = type(exc).__name__
            finally:
                _bound.GATE.release()

        thread = spawn_context_thread(run, name="memory-prefetch-nora")
        try:
            thread.start()
        except RuntimeError:
            _bound.GATE.release()
            self._log("error", started)
            return ""
        thread.join(PREFETCH_WAIT_S)
        if thread.is_alive():
            self._log("cut", started)
            return ""
        if "error" in box:
            self._log("error", started)
            return ""
        answer = box.get("answer") if isinstance(box.get("answer"), dict) else {}
        if answer.get("refused"):
            self._log("refused:%s" % str(answer.get("refused"))[:20], started)
            return ""
        items = answer.get("items") if isinstance(answer.get("items"), list) else []
        block, layers = render(items)
        self._log("served" if block else "empty", started, items=sum(layers.values()), chars=len(block), layers=layers)
        return block

    # -- the tools of the root ---------------------------------------------------------------------------------------

    def handle_tool_call(self, tool_name: str, args: dict, **kwargs) -> str:
        method = TOOL_METHODS.get(tool_name)
        if not method or _in_worker():
            return json.dumps({"error": f"unknown tool {tool_name}"})
        args = args if isinstance(args, dict) else {}
        try:
            person, _question, outcome = self._turn("")
        except Exception:
            person, outcome = "", "no_person"
        if outcome or not person:
            return json.dumps({"error": "no person is named for this conversation: nothing read or written"})
        bridge = self._bridge_or_none()
        if bridge is None:
            return json.dumps({"error": "Nora's memory cannot be reached from this profile"})
        if tool_name == "memory_search":
            body = {"query": str(args.get("query") or ""), "top_k": SEARCH_K}
        elif tool_name == "memory_remember":
            body = {"fact": str(args.get("fact") or "")}
        else:
            body = {"ref": str(args.get("ref") or "")}
        body["bridge_user"] = person
        if not _bound.GATE.acquire(timeout=TOOL_GATE_WAIT_S):
            return json.dumps({"error": "the memory is busy: try again"})
        try:
            answer = call_nora(bridge[0], bridge[1], f"{WHITELIST}.{method}", body, TOOL_TIMEOUT_S)
        except Exception as exc:
            return json.dumps({"error": f"the memory did not answer ({type(exc).__name__})"})
        finally:
            _bound.GATE.release()
        return json.dumps(answer if answer is not None else {}, ensure_ascii=False, default=str)


def register(ctx) -> None:
    """Register Nora's memory as a memory provider plugin (bundled: plugins/memory/nora)."""
    ctx.register_memory_provider(NoraMemoryProvider())
