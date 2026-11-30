# //// Neoffice — added file (no upstream equivalent): see _neoffice_reranked in plugins/memory/mem0/__init__.py.
"""The prefetch's memories reranked by a cross-encoder, only where mem0.json carries `neoffice_rerank` (30.11.2026, #3541).

Rule N4: without the block (the site key nora_memory_rerank off), the prefetch asks the same 10 candidates and injects
the same lines as before. With it, it asks `candidates`, keeps those above the vector floor, has them reordered, keeps
the best `keep` (and, with `min_score`, only those the reranker scores at it or above); a reranker that fails or is
late keeps the vector order.
"""
import importlib

from plugins.memory.mem0 import Mem0MemoryProvider

mem0 = importlib.import_module("plugins.memory.mem0")

CFG = {"url": "https://embeddings.example.test/rerank/v1", "api_key": "k", "candidates": 20, "keep": 2, "timeout_ms": 300,
       "min_score": None}
ITEMS = [{"id": "a", "memory": "Le client paie à 30 jours.", "score": 0.80},
         {"id": "b", "memory": "Paul gère les commandes de quincaillerie.", "score": 0.70},
         {"id": "c", "memory": "Le fournisseur livre le mardi.", "score": 0.60}]


def reply(*scores):
    return lambda cfg, payload: {"results": [{"index": i, "relevance_score": s} for i, s in enumerate(scores)]}


def test_no_block_no_config():
    assert mem0._neoffice_rerank_config(None) is None
    assert mem0._neoffice_rerank_config({"url": "https://x"}) is None  # no key: off, never a half-configured call


def test_a_whole_block_is_read_with_its_numbers():
    cfg = mem0._neoffice_rerank_config({"url": "https://x/rerank/v1/", "api_key": "k", "keep": "5"})
    assert cfg == {"url": "https://x/rerank/v1", "api_key": "k", "candidates": 20, "keep": 5, "timeout_ms": 300,
                   "min_score": None}
    assert mem0._neoffice_rerank_config({"url": "u", "api_key": "k", "min_score": "-2.5"})["min_score"] == -2.5


def test_without_config_the_items_are_untouched():
    assert mem0._neoffice_reranked("q", ITEMS, None) is ITEMS
    assert mem0._neoffice_reranked("q", None, None) is None


def test_the_reranker_s_order_and_the_best_keep():
    out = mem0._neoffice_reranked("Qui gère la quincaillerie ?", ITEMS, CFG, post=reply(0.1, 0.9, 0.5))
    assert [i["id"] for i in out] == ["b", "c"]
    assert out[0]["rerank_score"] == 0.9 and out[0]["score"] == 0.70  # the vector score stays for the recall floor


def test_a_reply_that_leaves_one_out_keeps_it_after_in_vector_order():
    partial = lambda cfg, payload: {"results": [{"index": 2, "relevance_score": 0.9}]}
    out = mem0._neoffice_reranked("q", ITEMS, {**CFG, "keep": 3}, post=partial)
    assert [i["id"] for i in out] == ["c", "a", "b"]


def test_min_score_drops_what_the_reranker_scores_below_it():
    out = mem0._neoffice_reranked("q", ITEMS, {**CFG, "keep": 3, "min_score": 0.0}, post=reply(-3.0, 4.0, 0.5))
    assert [i["id"] for i in out] == ["b", "c"]


def test_a_failing_or_late_reranker_keeps_the_vector_order():
    def boom(cfg, payload):
        raise TimeoutError("late")
    out = mem0._neoffice_reranked("q", ITEMS, CFG, post=boom)
    assert [i["id"] for i in out] == ["a", "b"]


class Backend:
    def __init__(self, results):
        self.results, self.top_ks = results, []

    def search(self, query, *, filters, top_k=10, rerank=True):
        self.top_ks.append(top_k)
        return [dict(r) for r in self.results]


def _provider(results, cfg=None):
    provider = Mem0MemoryProvider()
    provider.initialize("test-session")
    provider._user_id = "u123"
    provider._agent_id = "hermes"
    provider._backend = Backend(results)
    provider._neoffice_rerank_cfg = cfg
    return provider


def test_without_the_block_the_prefetch_asks_ten_and_injects_as_before(monkeypatch):
    called = []
    monkeypatch.setattr(mem0, "_neoffice_rerank_post", lambda cfg, payload: called.append(payload))
    provider = _provider(ITEMS)
    assert provider._neoffice_rerank_cfg is None  # no mem0.json block in a test home
    body = provider.prefetch("Qui gère la quincaillerie ?")
    assert set(provider._backend.top_ks) == {10} and not called
    assert [line for line in body.splitlines() if line.startswith("- ")] == [f"- {i['memory']}" for i in ITEMS]


def test_with_the_block_the_prefetch_injects_the_reranked_best(monkeypatch):
    sent = []

    def post(cfg, payload):
        sent.append(payload["documents"])
        return reply(0.1, 0.9, 0.5)(cfg, payload)

    monkeypatch.setattr(mem0, "_neoffice_rerank_post", post)
    below_floor = {"id": "z", "memory": "Une phrase sans rapport.", "score": 0.30}
    provider = _provider(ITEMS + [below_floor], cfg=CFG)
    body = provider.prefetch("Qui gère la quincaillerie ?")
    assert set(provider._backend.top_ks) == {20}
    lines = [line for line in body.splitlines() if line.startswith("- ")]
    assert lines == ["- Paul gère les commandes de quincaillerie.", "- Le fournisseur livre le mardi."]
    assert all("Une phrase sans rapport." not in docs for docs in sent)  # the vector floor comes first
# //// END Neoffice ////
