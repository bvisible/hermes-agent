# //// Neoffice — added file (no upstream equivalent): see _neoffice_memoize_search_embeddings in plugins/memory/mem0/__init__.py.
"""The recall embeds its question once (01.12.2026, maintenance#3541).

_merged_search runs mem0's search on the person's bucket, then on the company's, and each search embedded the same
question again: two calls to the embedding server for one recall (59 ms each from osiris). A search's vector is now kept
for a short while and given back for the same text; a memory written (add, update) is always embedded.
"""
import importlib

mem0 = importlib.import_module("plugins.memory.mem0")


class Model:
    def __init__(self):
        self.calls = []

    def embed(self, text, memory_action=None):
        self.calls.append((text, memory_action))
        return [float(len(text)), float(len(self.calls))]


class Memory:
    def __init__(self):
        self.embedding_model = Model()


def wrapped():
    memory = Memory()
    calls = memory.embedding_model.calls
    assert mem0._neoffice_memoize_search_embeddings(memory) is True
    return memory.embedding_model, calls


def test_the_same_search_twice_is_embedded_once_with_the_same_vector():
    model, calls = wrapped()
    first = model.embed("Quel est notre délai de paiement ?", "search")
    second = model.embed("Quel est notre délai de paiement ?", "search")
    assert first == second and len(calls) == 1


def test_another_question_is_embedded():
    model, calls = wrapped()
    model.embed("A ?", "search")
    model.embed("B ?", "search")
    assert [c[0] for c in calls] == ["A ?", "B ?"]


def test_a_memory_written_is_always_embedded():
    model, calls = wrapped()
    for action in ("add", "add", "update", None):
        model.embed("Le client paie à 30 jours.", action)
    assert len(calls) == 4


def test_the_vector_given_back_is_a_copy():
    model, _ = wrapped()
    v = model.embed("Q ?", "search")
    v.append(99.0)
    assert model.embed("Q ?", "search") != v


def test_an_old_vector_is_embedded_again(monkeypatch):
    model, calls = wrapped()
    now = [1000.0]
    monkeypatch.setattr(mem0.time, "monotonic", lambda: now[0])
    model.embed("Q ?", "search")
    now[0] += mem0._NEOFFICE_SEARCH_EMBED_TTL_S + 1
    model.embed("Q ?", "search")
    assert len(calls) == 2


def test_the_memo_is_bounded():
    model, calls = wrapped()
    for i in range(mem0._NEOFFICE_SEARCH_EMBED_SIZE + 5):
        model.embed(f"Q{i} ?", "search")
    model.embed("Q0 ?", "search")  # pushed out by the newer ones
    assert len(calls) == mem0._NEOFFICE_SEARCH_EMBED_SIZE + 6


def test_wrapping_twice_or_without_a_model_does_nothing():
    memory = Memory()
    assert mem0._neoffice_memoize_search_embeddings(memory) is True
    assert mem0._neoffice_memoize_search_embeddings(memory) is False
    assert mem0._neoffice_memoize_search_embeddings(None) is False
    assert mem0._neoffice_memoize_search_embeddings(object()) is False


def test_a_recall_over_two_buckets_embeds_its_question_once():
    """The provider's own _merged_search, on a backend whose search embeds like mem0's Memory.search."""
    memory = Memory()
    mem0._neoffice_memoize_search_embeddings(memory)

    class Backend:
        def search(self, query, *, filters, top_k=10, rerank=True):
            memory.embedding_model.embed(query, "search")
            return [{"id": f"{filters}", "memory": "x", "score": 0.9}]

    provider = mem0.Mem0MemoryProvider()
    provider.initialize("test-session")
    provider._user_id = "u123"
    provider._agent_id = "hermes"
    assert len(provider._scoped_read_buckets()) == 2
    provider._merged_search(Backend(), "Qui gère la quincaillerie ?", top_k=10, rerank=True)
    assert len(memory.embedding_model.calls) == 1
# //// END Neoffice ////
