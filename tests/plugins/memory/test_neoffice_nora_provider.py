# //// Neoffice — added file (no upstream equivalent): the `nora` memory provider (lot M3).
"""The ``nora`` memory provider (plugins/memory/nora): the person, the question, the bridge, the one-second window, the one call in
flight per process, the block, the tools of the root. Plan M3 v5 and its T-O5.

Plain unittest on purpose: it needs neither pytest nor the gateway, only the provider's own imports (the standard
library, PyYAML, agent.memory_provider, hermes_cli.kanban_task_person, gateway.session_context). A fake nora answers
on 127.0.0.1; a fake kanban.db holds the cards. Every person, fact and question below is invented.
"""

from __future__ import annotations

import ast
import http.server
import json
import logging
import os
import shutil
import sqlite3
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import yaml

from plugins.memory import nora as P
from plugins.memory.nora import bound

REPO = Path(__file__).resolve().parents[3]
MARK = "[Reply to the user in "  # read from the router's source by test_the_reply_directive_mark_is_the_routers


class _Nora(http.server.BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802 — the handler's name is http.server's
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        self.server.calls.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
        if self.server.delay:
            time.sleep(self.server.delay)
        data = json.dumps({"message": self.server.answer}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        return None


def _item(layer, text, **extra):
    return {"layer": layer, "text": text, "ref": extra.pop("ref", {}), **extra}


ITEMS = [
    _item("Memory", "Léa Exemple prefers invoices in English.", ref={"doctype": "NORA Knowledge Fact", "name": "F-1"},
          valid_from="2026-11-03T09:00:00+00:00"),
    _item("Doctrine", "A reduced rate applies to lodging.", ref={"route": "tva/taux", "chunk": 2, "generation": 7}),
    _item("Rules", "Fournisseur Inventé SA → 4400.", ref={"doctype": "NORA Booking Rule", "name": "R-9"}),
    _item("Memory", "The old supplier code was A (replaced on 2026-11-05 by: the code is B).",
          ref={"doctype": "NORA Knowledge Fact", "name": "F-2"}, replaced={"on": "2026-11-05"}),
    _item("Wiki", "Holidays are asked in the HR space.", ref={"route": "rh/conges", "chunk": 0, "generation": 3}),
    _item("Knowledge", "A sixth item that must not be served.", ref={"doctype": "NORA Knowledge Fact", "name": "F-6"}),
]


class _Base(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="nora-provider-")
        self.addCleanup(shutil.rmtree, self.root, True)
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Nora)
        self.server.calls, self.server.delay, self.server.answer = [], 0.0, {"items": ITEMS, "timings": {"ms": 12}}
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.url = "http://127.0.0.1:%d" % self.server.server_address[1]
        self.site = os.path.join(self.root, "site_config.json")
        with open(self.site, "w", encoding="utf-8") as fh:
            json.dump({"nora_frappe_token": "bridgekey:bridgesecret"}, fh)
        self._config(self.root, {"neoffice-frappe": self._env(), "neoffice-wiki": {"env": {"SITE_CONFIG": self.site}}})
        self.pole = os.path.join(self.root, "profiles", "compta")
        os.makedirs(self.pole)
        self._config(self.pole, {"neoffice-compta": self._env(task=True), "neoffice-wiki": {"env": {"SITE_CONFIG": self.site}}})
        env = {k: v for k, v in os.environ.items() if k not in ("HERMES_KANBAN_TASK", "HERMES_SESSION_USER_ID")}
        patcher = mock.patch.dict(os.environ, env, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self._free_gate)

    def _free_gate(self):
        self.assertTrue(bound.GATE.acquire(timeout=10), "a call of a test still holds the place")
        bound.GATE.release()

    def _env(self, task=False):
        env = {"SITE_CONFIG": self.site, "FRAPPE_URL": self.url, "HERMES_HOME": "${HERMES_HOME}"}
        if task:
            env["HERMES_KANBAN_TASK"] = "${HERMES_KANBAN_TASK}"
        return {"command": "python", "args": ["server.py"], "env": env}

    @staticmethod
    def _config(home, servers):
        with open(os.path.join(home, "config.yaml"), "w", encoding="utf-8") as fh:
            yaml.safe_dump({"memory": {"provider": "nora"}, "mcp_servers": servers}, fh)

    def _board(self, task_id, title, body, subs):
        conn = sqlite3.connect(os.path.join(self.root, "kanban.db"))
        conn.execute("CREATE TABLE IF NOT EXISTS tasks (id TEXT PRIMARY KEY, title TEXT NOT NULL, body TEXT)")
        conn.execute(
            "CREATE TABLE IF NOT EXISTS kanban_notify_subs (task_id TEXT NOT NULL, platform TEXT NOT NULL, "
            "chat_id TEXT NOT NULL, user_id TEXT)"
        )
        conn.execute("INSERT INTO tasks VALUES (?, ?, ?)", (task_id, title, body))
        for platform, chat_id, user_id in subs:
            conn.execute("INSERT INTO kanban_notify_subs VALUES (?, ?, ?, ?)", (task_id, platform, chat_id, user_id))
        conn.commit()
        conn.close()

    def _provider(self, home):
        provider = P.NoraMemoryProvider()
        provider.initialize("session-test", hermes_home=home, platform="kanban")
        return provider

    def _worker(self, task_id):
        os.environ["HERMES_KANBAN_TASK"] = task_id
        return self._provider(self.pole)


def _sub(person):
    return ("webhook", "webhook:nora_chat:thread-1:user:%s" % person, "")


class TheWorker(_Base):
    def test_a_worker_reads_its_cards_sole_person_and_title(self):
        self._board("t1", "Quel taux pour un hôtel ?", "[ctx]\n\nQuel taux pour un hôtel ?\n\n" + MARK + "French.]",
                    [_sub("lea.exemple@example.test"), _sub("lea.exemple@example.test")])
        block = self._worker("t1").prefetch("skills… work kanban task t1")
        self.assertEqual(len(self.server.calls), 1)
        call = self.server.calls[0]
        self.assertEqual(call["path"], "/api/method/nora.api.recall.search")
        self.assertEqual(call["auth"], "token bridgekey:bridgesecret")
        self.assertEqual(call["body"], {"question": "Quel taux pour un hôtel ?", "k": 5,
                                        "bridge_user": "lea.exemple@example.test"})
        self.assertTrue(block.startswith(P.HEADER))

    def test_a_card_two_people_follow_gets_the_fixed_line_and_no_call(self):
        """T-O5, the provider's part: red when the person is read by latest_sub instead of sole_person."""
        self._board("t2", "Mon solde de vacances ?", "Mon solde de vacances ?",
                    [_sub("lea.exemple@example.test"), _sub("marc.essai@example.test")])
        provider = self._worker("t2")
        self.assertEqual(provider.prefetch("work kanban task t2"), P.SHARED_CARD)
        self.assertEqual(self.server.calls, [])
        self.assertEqual(provider.counts["shared_task"], 1)

    def test_a_card_whose_subs_name_nobody_gets_no_call(self):
        self._board("t3", "Bonjour", "Bonjour", [("webhook", "webhook:other:1", "")])
        provider = self._worker("t3")
        self.assertEqual(provider.prefetch("work kanban task t3"), "")
        self.assertEqual(self.server.calls, [])
        self.assertEqual(provider.counts["no_person"], 1)

    def test_a_title_of_200_characters_is_the_whole_message_cut_before_the_reply_directive(self):
        message = "Pour la facture du fournisseur inventé, " + "avec une ligne de transport et une ligne de matériel " * 6
        message = message.strip()
        self.assertGreater(len(message), 200)
        body = "[Suite du fil : rien]\n\n" + message + "\n\n" + MARK + "French. Do not reply in any other language.]"
        self._board("t4", message[:200], body, [_sub("lea.exemple@example.test")])
        router = types.ModuleType("gateway.nora_chat_router")
        router.REPLY_DIRECTIVE_MARK = MARK
        with mock.patch.dict(sys.modules, {"gateway.nora_chat_router": router}):
            self._worker("t4").prefetch("whole card")
        self.assertEqual(self.server.calls[0]["body"]["question"], message)

    def test_a_worker_has_no_tools_and_no_usage_block(self):
        self._board("t5", "x", "x", [_sub("lea.exemple@example.test")])
        provider = self._worker("t5")
        self.assertEqual(provider.get_tool_schemas(), [])
        self.assertEqual(provider.system_prompt_block(), "")


class TheSharedCardGuard(_Base):
    """T-O5, the forget's part: a worker's « forget » on a card several people follow never leaves (plan v5)."""

    def _guard(self, task_id):
        os.environ["HERMES_KANBAN_TASK"] = task_id
        return P.shared_card_refusal(self.pole)

    def test_a_card_two_people_follow_cannot_forget(self):
        self._board("g1", "Oublie ça", "Oublie ça", [_sub("lea.exemple@example.test"), _sub("marc.essai@example.test")])
        self.assertEqual(self._guard("g1"), P.SHARED_CARD_REFUSAL)

    def test_a_card_one_person_follows_may_forget(self):
        self._board("g2", "Oublie ça", "Oublie ça", [_sub("lea.exemple@example.test"), _sub("lea.exemple@example.test")])
        self.assertIsNone(self._guard("g2"))

    def test_a_card_whose_subs_name_nobody_is_left_to_nora(self):
        """The call then names nobody (bridge_user empty) and nora refuses it (NOBODY): nothing to add here."""
        self._board("g3", "Oublie ça", "Oublie ça", [("webhook", "webhook:other:1", "")])
        self.assertIsNone(self._guard("g3"))

    def test_the_root_is_not_a_card(self):
        self.assertIsNone(P.shared_card_refusal(self.root))

    def test_an_unreadable_card_forgets_nothing(self):
        with open(os.path.join(self.root, "kanban.db"), "wb") as fh:
            fh.write(b"not a database, " * 64)
        self.assertEqual(self._guard("g4"), P.UNREAD_CARD_REFUSAL)

    def test_the_mcp_handler_asks_the_guard_before_the_call_leaves(self):
        """tools/mcp_tool_handlers.py: the guard named for frappe_memory_forget, asked in the tool's handler after the stop
        check and before the trust gate, its refusal returned as the tool's error; and it fails closed."""
        tree = ast.parse((REPO / "tools" / "mcp_tool_handlers.py").read_text(encoding="utf-8"))
        functions = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        guard = functions["_neoffice_shared_card_refusal"]
        guard_text = ast.unparse(guard)
        self.assertIn("from plugins.memory.nora import shared_card_refusal", guard_text)
        self.assertIn("return _NEOFFICE_GUARD_DOWN_TEXT", guard_text)
        tools = next(
            n.value for n in tree.body
            if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "_NEOFFICE_ONE_PERSON_TOOLS"
        )
        self.assertEqual(ast.literal_eval(tools.args[0]), {"frappe_memory_forget"})
        maker = functions["_make_tool_handler"]  # the file has another `_handler`, the one of another maker
        handler = ast.unparse(next(n for n in maker.body if isinstance(n, ast.FunctionDef) and n.name == "_handler"))
        stopped = handler.index("_neoffice_task_stopped()")
        asked = handler.index("_shared = _neoffice_shared_card_refusal(server_name, tool_name)")
        returned = handler.index("return tool_error(_shared)")
        gate = handler.index("_trust_gate_check(")
        self.assertLess(stopped, asked)
        self.assertLess(asked, returned)
        self.assertLess(returned, gate)


class TheRoot(_Base):
    def test_the_root_reads_the_author_of_the_turn_by_the_gateways_rule(self):
        cases = {
            "lea.exemple@example.test": "lea.exemple@example.test",
            "Administrator": "Administrator",
            "webhook:nora_chat:1@x": None,
            "+41790000000": None,
            "": None,
        }
        for raw, person in cases.items():
            self.server.calls.clear()
            os.environ["HERMES_SESSION_USER_ID"] = raw
            provider = self._provider(self.root)
            provider.prefetch("Quel est mon code fournisseur ?")
            if person is None:
                self.assertEqual(self.server.calls, [], raw)
                self.assertEqual(provider.counts["no_person"], 1, raw)
            else:
                self.assertEqual(self.server.calls[0]["body"]["bridge_user"], person, raw)
                self.assertEqual(self.server.calls[0]["body"]["question"], "Quel est mon code fournisseur ?")

    def test_the_tools_are_the_roots_alone_and_name_the_person(self):
        os.environ["HERMES_SESSION_USER_ID"] = "lea.exemple@example.test"
        provider = self._provider(self.root)
        self.assertEqual([s["name"] for s in provider.get_tool_schemas()],
                         ["memory_search", "memory_remember", "memory_forget"])
        self.assertIn("memory_forget", provider.system_prompt_block())
        self.server.answer = {"ok": True}
        for tool, args, method, field in (
            ("memory_search", {"query": "code"}, "frappe_memory_recall", "query"),
            ("memory_remember", {"fact": "Je préfère le vert."}, "frappe_memory_remember", "fact"),
            ("memory_forget", {"ref": "F-1"}, "frappe_memory_forget", "ref"),
        ):
            self.server.calls.clear()
            self.assertEqual(json.loads(provider.handle_tool_call(tool, args)), {"ok": True})
            call = self.server.calls[0]
            self.assertEqual(call["path"], "/api/method/nora.api.frappe_tools_whitelist." + method)
            self.assertEqual(call["body"]["bridge_user"], "lea.exemple@example.test")
            self.assertEqual(call["body"][field], args[field])
        # the search asks for ten items under the name the whitelisted tool reads (`top_k`), never `k`
        self.server.calls.clear()
        provider.handle_tool_call("memory_search", {"query": "code"})
        self.assertEqual(self.server.calls[0]["body"].get("top_k"), P.SEARCH_K)
        self.assertNotIn("k", self.server.calls[0]["body"])

    def test_a_tool_without_a_person_calls_nothing(self):
        os.environ["HERMES_SESSION_USER_ID"] = "webhook:nora_chat:9"
        answer = json.loads(self._provider(self.root).handle_tool_call("memory_remember", {"fact": "x"}))
        self.assertIn("error", answer)
        self.assertEqual(self.server.calls, [])


class TheBound(_Base):
    def test_a_call_that_answers_in_800_ms_is_served_not_cut(self):
        """The window is one second: a recall that a loaded box answers in 0.8 s still reaches the turn (lot M3, window A)."""
        os.environ["HERMES_SESSION_USER_ID"] = "lea.exemple@example.test"
        self.server.delay = 0.8
        provider = self._provider(self.root)
        block = provider.prefetch("Quel taux ?")
        self.assertTrue(block.startswith(P.HEADER))
        self.assertEqual(provider.counts["cut"], 0)
        self.assertEqual(P.PREFETCH_WAIT_S, 1.0)

    def test_past_the_window_the_turn_starts_without_memory_and_the_place_stays_taken(self):
        os.environ["HERMES_SESSION_USER_ID"] = "lea.exemple@example.test"
        self.server.delay = 1.5
        first, second = self._provider(self.root), self._provider(self.root)
        started = time.monotonic()
        self.assertEqual(first.prefetch("Quel taux ?"), "")
        self.assertLess(time.monotonic() - started, 1.4)
        self.assertEqual(first.counts["cut"], 1)
        # another session of the same process: the one place is still held by the call in flight
        self.assertEqual(second.prefetch("Quel taux ?"), "")
        self.assertEqual(second.counts["busy"], 1)
        self.assertEqual(len(self.server.calls), 1)

    def test_the_bound_is_one_module_object(self):
        self.assertIs(sys.modules["plugins.memory.nora.bound"].GATE, bound.GATE)
        self.assertIs(P._bound, bound)


class TheBridge(_Base):
    def test_the_bridge_is_read_as_the_generated_server_reads_it(self):
        self.assertEqual(P.read_bridge(self.root), (self.url, "bridgekey:bridgesecret"))
        self.assertEqual(P.read_bridge(self.pole), (self.url, "bridgekey:bridgesecret"))
        with open(self.site, "w", encoding="utf-8") as fh:
            json.dump({"nora_collective_api_key": "collective:secret"}, fh)
        self.assertEqual(P.read_bridge(self.pole), (self.url, "collective:secret"))
        env = self._env(task=True)
        env["env"]["FRAPPE_TOKEN"] = "envkey:envsecret"
        self._config(self.pole, {"neoffice-compta": env})
        self.assertEqual(P.read_bridge(self.pole), (self.url, "envkey:envsecret"))

    def test_no_bridge_when_the_server_has_no_address_or_two_disagree(self):
        placeholder = self._env(task=True)
        placeholder["env"]["FRAPPE_URL"] = "${FRAPPE_URL}"
        self._config(self.pole, {"neoffice-compta": placeholder, "neoffice-wiki": {"env": {"SITE_CONFIG": self.site}}})
        self.assertIsNone(P.read_bridge(self.pole))
        other = self._env()
        other["env"]["FRAPPE_URL"] = "http://127.0.0.1:1"
        self._config(self.pole, {"neoffice-compta": self._env(), "neoffice-rh": other})
        self.assertIsNone(P.read_bridge(self.pole))
        with open(self.site, "w", encoding="utf-8") as fh:
            json.dump({"nora_frappe_token": "no-colon"}, fh)
        self._config(self.pole, {"neoffice-compta": self._env()})
        self.assertIsNone(P.read_bridge(self.pole))

    def test_without_a_bridge_no_call_and_one_log_line(self):
        self._board("t6", "Quel taux ?", "Quel taux ?", [_sub("lea.exemple@example.test")])
        self._config(self.pole, {"neoffice-wiki": {"env": {"SITE_CONFIG": self.site}}})
        with self.assertLogs(P.logger, level="INFO") as logs:
            for _ in range(3):
                provider = self._worker("t6")
                self.assertEqual(provider.prefetch("card"), "")
                self.assertEqual(provider.counts["no_bridge"], 1)
        self.assertEqual(self.server.calls, [])
        self.assertEqual(sum("no address or token" in line for line in logs.output), 1)


class TheBlock(_Base):
    def test_the_block_holds_the_header_and_five_items_within_2000_characters(self):
        self.assertLessEqual(len(P.HEADER), P.HEADER_MAX)
        block, layers = P.render(ITEMS)
        lines = block.split("\n")
        self.assertEqual(lines[0], P.HEADER)
        self.assertEqual(len(lines), 6)
        self.assertNotIn("sixth item", block)
        self.assertEqual(layers, {"Memory": 2, "Doctrine": 1, "Rules": 1, "Wiki": 1})
        self.assertIn("(said 2026-11-03)", lines[1])
        self.assertIn("(tva/taux#2)", lines[2])
        self.assertIn("(rule R-9)", lines[3])
        self.assertTrue(lines[4].endswith("[replaced]"))
        long = [_item("Wiki", "mot " * 900, ref={"route": "r/%d" % i, "chunk": i}) for i in range(5)]
        block, _ = P.render(long)
        self.assertLessEqual(len(block), P.MAX_CHARS)
        self.assertEqual(len(block.split("\n")), 6)
        self.assertEqual(P.render([]), ("", {}))

    def test_a_refusal_of_nora_injects_nothing(self):
        os.environ["HERMES_SESSION_USER_ID"] = "lea.exemple@example.test"
        self.server.answer = {"refused": "OFF_TURN"}
        provider = self._provider(self.root)
        self.assertEqual(provider.prefetch("Quel taux ?"), "")
        self.assertEqual(provider.counts["refused:OFF_TURN"], 1)

    def test_on_turn_start_and_sync_turn_call_nothing(self):
        os.environ["HERMES_SESSION_USER_ID"] = "lea.exemple@example.test"
        provider = self._provider(self.root)
        provider.on_turn_start(1, "<memory-context>…</memory-context> Quel taux ?")
        provider.sync_turn("Quel taux ?", "8,1 %", session_id="s", messages=[], turn_author={"id": "x"})
        self.assertEqual(self.server.calls, [])

    def test_the_log_never_holds_a_text(self):
        os.environ["HERMES_SESSION_USER_ID"] = "lea.exemple@example.test"
        with self.assertLogs(P.logger, level="INFO") as logs:
            self._provider(self.root).prefetch("Quel est le code secret du fournisseur inventé ?")
        joined = "\n".join(logs.output)
        self.assertIn('"outcome": "served"', joined)
        for text in ["code secret", "lea.exemple"] + [i["text"][:20] for i in ITEMS]:
            self.assertNotIn(text, joined)

    def test_no_recall_indicator(self):
        self.assertIsNone(self._provider(self.root).recall_status())


class TheSources(unittest.TestCase):
    """The provider repeats two texts of the gateway; these read them at their source, so a change there is seen."""

    def test_the_keep_rule_is_the_gateways_word_for_word(self):
        rule = 'raw if (("@" in raw and not raw.startswith("webhook:")) or raw == "Administrator") else ""'
        self.assertIn("keep = " + rule, (REPO / "tools" / "mcp_tool_handlers.py").read_text(encoding="utf-8"))
        self.assertIn("return " + rule, (REPO / "plugins" / "memory" / "nora" / "__init__.py").read_text(encoding="utf-8"))

    def test_the_reply_directive_mark_is_the_routers(self):
        tree = ast.parse((REPO / "gateway" / "nora_chat_router.py").read_text(encoding="utf-8"))
        found = [
            node.value.value
            for node in tree.body
            if isinstance(node, ast.Assign)
            and any(getattr(t, "id", None) == "REPLY_DIRECTIVE_MARK" for t in node.targets)
        ]
        self.assertEqual(found, [MARK])

    def test_the_title_cut_is_the_routers(self):
        source = (REPO / "gateway" / "nora_chat_router.py").read_text(encoding="utf-8")
        self.assertIn('return msg[:%d] or "Demande"' % P.TITLE_CUT, source)


class TheRegistration(unittest.TestCase):
    def test_register_hands_one_provider(self):
        got = []
        P.register(types.SimpleNamespace(register_memory_provider=got.append))
        self.assertEqual(len(got), 1)
        self.assertIsInstance(got[0], P.NoraMemoryProvider)
        self.assertEqual(got[0].name, "nora")
        self.assertIn("register_memory_provider", (REPO / "plugins" / "memory" / "nora" / "__init__.py").read_text())


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    unittest.main()
