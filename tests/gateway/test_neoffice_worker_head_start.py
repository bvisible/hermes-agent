# //// Neoffice — added file (no upstream equivalent): the tests of the head start of a pole's worker (neoffice-maintenance#3574).
"""The worker interpreter of a pole launched when the chat router picks the pole (gateway/neoffice_worker_head_start.py).

Proved here: off, nothing is launched and the owner spawns exactly as before; on, one launch per pole, taken by the owner only when
its spawn is the very one the owner computes, closed when the fast path answers or after its lifetime; a launched interpreter
imports third-party SDKs only, before its hello. The end-to-end proof with a real interpreter (nothing left behind, the hello read
by the owner's own reader) is in test_neoffice_worker_head_start_process.py."""
import asyncio
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from gateway import neoffice_worker_head_start as head


class FakeProcess:
    _next = 41000

    def __init__(self, *args, **kwargs):
        FakeProcess._next += 1
        self.pid = FakeProcess._next
        self.args, self.kwargs = args, kwargs
        self.returncode = None
        self.closed = False
        self.killed = False
        self.waited = None

    def poll(self):
        return self.returncode

    def kill(self):
        self.killed = True
        self.returncode = -9

    def wait(self, timeout=None):
        self.waited = timeout
        return self.returncode


@pytest.fixture
def pole(tmp_path, monkeypatch):
    """A pole home with a config.yaml; the owner's spawn of today for it; Popen and the closing recorded, nothing really started."""
    home = (tmp_path / "profiles" / "ventes").resolve()
    home.mkdir(parents=True)
    state = SimpleNamespace(home=home, spawned=[], closed=[])

    def write_config(text):
        (home / "config.yaml").write_text(text, encoding="utf-8")
        head._config_cache.clear()

    state.write_config = write_config
    write_config("model: {default: nora}\n")
    monkeypatch.setattr(head, "_pole_home", lambda name: home)
    spec = ([sys.executable, "-m", "agent.managed_worker"], Path("/srv/hermes"), {"HERMES_HOME": str(home), "A": "1"}, True)
    state.spec = spec
    monkeypatch.setattr(head, "_owner_spawn_spec", lambda h: spec)

    def popen(*args, **kwargs):
        process = FakeProcess(*args, **kwargs)
        state.spawned.append(process)
        return process

    monkeypatch.setattr(head.subprocess, "Popen", popen)

    def close(started):
        started.process.closed = True
        started.process.returncode = -15
        state.closed.append(started.process)

    monkeypatch.setattr(head, "_dispose", close)  # closed at once here; the real one closes on a thread of its own
    monkeypatch.setattr(head, "LIFETIME_S", 30.0)
    head._launched.clear()
    yield state
    head._launched.clear()


ON = "neoffice:\n  worker_head_start: true\n"


@pytest.mark.parametrize("config", ["model: {default: nora}\n", "neoffice: {}\n", "neoffice:\n  worker_head_start: 'true'\n",
                                    "neoffice:\n  worker_head_start: 1\n", "neoffice: text\n", "worker_head_start: true\n"])
def test_off_nothing_is_launched(pole, config):
    pole.write_config(config)
    assert head.launch("ventes") is None
    assert pole.spawned == [] and head._launched == {}


def test_off_the_owner_takes_nothing(pole):
    argv, cwd, env, piped = pole.spec
    assert head.take(str(pole.home), argv, cwd, env, piped) is None


def test_on_a_pole_is_launched_once_as_the_owner_spawns_it(pole):
    pole.write_config(ON)
    process = head.launch("ventes")
    assert process is pole.spawned[0]
    argv, cwd, env, _piped = pole.spec
    assert list(process.args[0]) == argv
    kwargs = process.kwargs
    assert kwargs["cwd"] == cwd and kwargs["stdin"] == subprocess.PIPE and kwargs["stdout"] == subprocess.PIPE
    assert kwargs["stderr"] == subprocess.PIPE
    from gateway.session_managed_worker import WORKER_POPEN
    assert {k: kwargs[k] for k in WORKER_POPEN} == WORKER_POPEN
    assert kwargs["env"] == {**env, head.PRELOAD_ENV: "1"}  # the owner's env, plus the one variable the interpreter removes
    assert head.launch("ventes") is None and len(pole.spawned) == 1  # one per pole at a time


def test_on_the_owner_takes_the_launch_when_its_spawn_is_the_same(pole):
    pole.write_config(ON)
    process = head.launch("ventes")
    argv, cwd, env, piped = pole.spec
    assert head.take(str(pole.home), argv, cwd, env, piped) is process
    assert head._launched == {} and pole.closed == []
    assert head.take(str(pole.home), argv, cwd, env, piped) is None  # taken once


@pytest.mark.parametrize("change", ["env", "cwd", "stderr", "argv"])
def test_a_launch_whose_spawn_differs_is_closed_and_the_owner_spawns(pole, change):
    pole.write_config(ON)
    process = head.launch("ventes")
    argv, cwd, env, piped = pole.spec
    if change == "env":
        env = {**env, "A": "2"}
    elif change == "cwd":
        cwd = Path("/elsewhere")
    elif change == "stderr":
        piped = False
    else:
        argv = [sys.executable, "-m", "agent.other"]
    assert head.take(str(pole.home), argv, cwd, env, piped) is None
    assert pole.closed == [process] and head._launched == {}


def test_a_launch_that_ended_is_not_taken(pole):
    pole.write_config(ON)
    process = head.launch("ventes")
    process.returncode = 1
    argv, cwd, env, piped = pole.spec
    assert head.take(str(pole.home), argv, cwd, env, piped) is None
    assert pole.closed == [process]


def test_the_fast_path_answered_the_launch_is_thrown_away(pole):
    pole.write_config(ON)
    process = head.launch("ventes")
    head.discard("ventes")
    assert pole.closed == [process] and head._launched == {}
    argv, cwd, env, piped = pole.spec
    assert head.take(str(pole.home), argv, cwd, env, piped) is None


def test_a_launch_nobody_takes_is_thrown_away_after_its_lifetime(pole, monkeypatch):
    monkeypatch.setattr(head, "LIFETIME_S", 0.2)
    pole.write_config(ON)
    process = head.launch("ventes")
    deadline = time.monotonic() + 5
    while not pole.closed and time.monotonic() < deadline:
        time.sleep(0.05)
    assert pole.closed == [process] and head._launched == {}


def test_closing_never_runs_on_the_callers_thread(monkeypatch):  # without the fixture: the real _dispose
    import threading
    seen = []
    monkeypatch.setattr(head, "_close", lambda started: seen.append(threading.current_thread().name))
    started = head._Launch(FakeProcess(), "spec", "ventes")
    head._dispose(started)
    deadline = time.monotonic() + 5
    while not seen and time.monotonic() < deadline:
        time.sleep(0.01)
    assert seen == ["worker-head-start-close"]


def test_a_launch_that_fails_costs_the_turn_nothing(pole, monkeypatch):
    pole.write_config(ON)

    def boom(*args, **kwargs):
        raise OSError("no fork")

    monkeypatch.setattr(head.subprocess, "Popen", boom)
    assert head.launch("ventes") is None and head._launched == {}


# --- the owner's spawn ------------------------------------------------------------------------------------------------------------
def _spawn_with(monkeypatch, taken):
    """Plays gateway.session_managed_worker._spawn_registered_worker with ``take`` answering ``taken``; returns (result, spawns)."""
    from gateway import session_managed_worker as managed
    from gateway import session_managed_worker_log, session_worker_spawn
    spawns = []

    async def acquire(spawn, *args, **kwargs):
        spawns.append((args, kwargs))
        return FakeProcess()

    monkeypatch.setattr(session_worker_spawn, "acquire_process", acquire)
    monkeypatch.setattr(session_managed_worker_log, "worker_log_path", lambda profile_id: None)
    monkeypatch.setattr(managed, "_worker_env", lambda authority: {"A": "1"})
    monkeypatch.setattr(managed, "_mark_spawning", lambda authority, ref, row: {})
    monkeypatch.setattr(managed, "_latched_stop_cause", lambda authority, session_id, generation: None)
    asked = []

    def take(profile_id, argv, cwd, env, stderr_piped):
        asked.append((profile_id, argv, cwd, env, stderr_piped))
        return taken

    monkeypatch.setattr(head, "take", take)
    authority = SimpleNamespace(profile_id="/profiles/ventes")
    result = asyncio.run(managed._spawn_registered_worker(authority, SimpleNamespace(session_id="s1"), {"generation": 1}))
    return result, spawns, asked


def test_the_owner_spawns_as_before_when_nothing_is_taken(monkeypatch):
    result, spawns, asked = _spawn_with(monkeypatch, None)
    assert len(spawns) == 1
    args, kwargs = spawns[0]
    from gateway import session_managed_worker as managed
    assert args == ([sys.executable, "-m", "agent.managed_worker"],)
    assert kwargs == {"cwd": Path(managed.__file__).resolve().parents[1], "stdin": subprocess.PIPE, "env": {"A": "1"},
                      "stdout": subprocess.PIPE, "stderr": subprocess.DEVNULL, **managed.WORKER_POPEN}
    assert asked == [("/profiles/ventes", [sys.executable, "-m", "agent.managed_worker"], kwargs["cwd"], {"A": "1"}, False)]
    assert result[1] is result[0].process


def test_a_take_that_fails_lets_the_owner_spawn_as_before(monkeypatch):
    from gateway import session_managed_worker as managed
    from gateway import session_managed_worker_log, session_worker_spawn
    spawns = []

    async def acquire(spawn, *args, **kwargs):
        spawns.append(args)
        return FakeProcess()

    monkeypatch.setattr(session_worker_spawn, "acquire_process", acquire)
    monkeypatch.setattr(session_managed_worker_log, "worker_log_path", lambda profile_id: None)
    monkeypatch.setattr(managed, "_worker_env", lambda authority: {"A": "1"})
    monkeypatch.setattr(managed, "_mark_spawning", lambda authority, ref, row: {})
    monkeypatch.setattr(managed, "_latched_stop_cause", lambda authority, session_id, generation: None)

    def broken(*args):
        raise RuntimeError("a defect of the head start")

    monkeypatch.setattr(head, "take", broken)
    authority = SimpleNamespace(profile_id="/profiles/ventes")
    worker, process = asyncio.run(managed._spawn_registered_worker(authority, SimpleNamespace(session_id="s1"), {"generation": 1}))
    assert len(spawns) == 1 and worker.process is process


def test_take_never_raises(pole, monkeypatch):
    pole.write_config(ON)
    head.launch("ventes")  # something is launched: take does its work, and that work fails
    monkeypatch.setattr(head, "_key", lambda profile_id: 1 / 0)
    argv, cwd, env, piped = pole.spec
    assert head.take(str(pole.home), argv, cwd, env, piped) is None


def test_the_owner_uses_the_launch_it_takes_and_spawns_nothing(monkeypatch):
    launched = FakeProcess()
    result, spawns, _asked = _spawn_with(monkeypatch, launched)
    assert spawns == []
    worker, process = result
    assert process is launched and worker.process is launched


# --- the launched interpreter -------------------------------------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]


def _tree_packages():
    """Top-level names of this tree's own modules: a launched interpreter must load none of them before its adoption."""
    names = set()
    for path in ROOT.iterdir():
        if path.is_dir() and (path / "__init__.py").exists():
            names.add(path.name)
        elif path.suffix == ".py":
            names.add(path.stem)
    return names - {"tests"}


def _play(code, preload):
    import os
    env = {k: v for k, v in os.environ.items() if k != head.PRELOAD_ENV}
    if preload:
        env[head.PRELOAD_ENV] = "1"
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120, check=False)
    assert done.returncode == 0, done.stderr[-2000:]
    return done.stdout.strip().splitlines()[-1]


MAIN_PROBE = """
import json, os, sys
from agent import managed_worker as m
order = []
real_preload = m.preload_third_party
def preload():
    order.append('preload')
    real_preload()
m.preload_third_party = preload
before_hello = {}
def hello():
    before_hello['modules'] = sorted(sys.modules)
    before_hello['var'] = os.environ.get(m.PRELOAD_ENV)
    order.append('hello')
    return {'pid': os.getpid(), 'birth': 0, 'ancestors': []}
m.hello = hello
def no_frame(stream):
    raise RuntimeError('no bootstrap in this probe')
m.read_frame = no_frame
m.main()
print(json.dumps({'order': order, 'var': before_hello['var'], 'modules': before_hello['modules']}), file=sys.stderr)
sys.stderr.flush()
"""


def _main_probe(preload):
    import json
    import os
    env = {k: v for k, v in os.environ.items() if k != head.PRELOAD_ENV}
    if preload:
        env[head.PRELOAD_ENV] = "1"
    done = subprocess.run([sys.executable, "-c", MAIN_PROBE], cwd=ROOT, env=env, capture_output=True, timeout=120, check=False)
    lines = [line for line in done.stderr.decode("utf-8", "replace").splitlines() if line.startswith('{"order"')]
    assert lines, done.stderr[-2000:]
    return json.loads(lines[-1])


def test_a_launched_interpreter_preloads_before_its_hello_and_drops_the_variable():
    seen = _main_probe(preload=True)
    assert seen["order"] == ["preload", "hello"]
    assert seen["var"] is None
    assert "openai" in seen["modules"] and "mcp" in seen["modules"] and "openai.resources.chat" in seen["modules"]


def test_a_worker_spawned_as_before_preloads_nothing():
    seen = _main_probe(preload=False)
    assert seen["order"] == ["hello"]
    assert "openai" not in seen["modules"] and "mcp" not in seen["modules"]


def test_the_preload_loads_no_module_of_this_tree():
    loaded = _play("import sys\nfrom agent import managed_worker as m\nbefore = set(sys.modules)\nm.preload_third_party()\n"
                   "print(' '.join(sorted(set(sys.modules) - before)))", preload=False).split()
    assert "openai" in loaded and "mcp" in loaded
    tree = _tree_packages()
    assert not [name for name in loaded if name.split(".")[0] in tree]


# --- after the review of 01.12: the lifetime spares a taken launch, nothing raises, nothing is done for nothing ----------------------
def test_a_taken_launch_is_not_closed_when_its_lifetime_ends(pole, monkeypatch):
    import threading
    monkeypatch.setattr(head, "LIFETIME_S", 0.2)
    expired = threading.Event()
    real_expire = head._expire

    def expire(key, started):
        real_expire(key, started)
        expired.set()

    monkeypatch.setattr(head, "_expire", expire)
    pole.write_config(ON)
    process = head.launch("ventes")
    argv, cwd, env, piped = pole.spec
    assert head.take(str(pole.home), argv, cwd, env, piped) is process
    assert expired.wait(5)  # its lifetime has run out
    assert pole.closed == [] and process.returncode is None  # the task's worker is left alone


def test_the_lifetime_of_a_replaced_launch_leaves_the_new_one(pole):
    pole.write_config(ON)
    first = head.launch("ventes")
    key = head._key(pole.home)
    first_started = head._launched[key]
    first.returncode = 1  # it ended: the next choice of the pole launches again
    second = head.launch("ventes")
    assert second is not first and pole.closed == [first]
    head._expire(key, first_started)  # the first one's lifetime runs out
    assert head._launched[key].process is second and pole.closed == [first]


def test_discard_never_raises(pole, monkeypatch):
    pole.write_config(ON)
    head.launch("ventes")

    def broken(started):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(head, "_dispose", broken)
    head.discard("ventes")  # the answer is given already: nothing may come out of here
    assert head._launched == {}


def test_without_a_thread_to_close_it_the_launch_is_killed_here(monkeypatch):  # without the fixture: the real _dispose
    class NoThread:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            raise RuntimeError("can't start new thread")

    monkeypatch.setattr(head, "threading", SimpleNamespace(Thread=NoThread))
    process = FakeProcess()
    head._dispose(head._Launch(process, "spec", "ventes"))  # never raises
    assert process.killed and process.waited == 1


def test_a_launch_whose_lifetime_cannot_start_is_not_kept(pole, monkeypatch):
    import threading

    class NoTimer:
        def __init__(self, *args, **kwargs):
            self.daemon = False

        def start(self):
            raise RuntimeError("can't start new thread")

    monkeypatch.setattr(head, "threading", SimpleNamespace(Timer=NoTimer, Thread=threading.Thread))
    pole.write_config(ON)
    assert head.launch("ventes") is None
    assert head._launched == {} and pole.spawned[0].killed


def test_take_and_discard_do_nothing_when_nothing_is_launched(monkeypatch):
    head._launched.clear()
    resolved = []
    monkeypatch.setattr(head, "_key", lambda value: resolved.append(value) or str(value))
    monkeypatch.setattr(head, "_pole_home", lambda name: resolved.append(name) or Path("/profiles") / name)
    assert head.take("/profiles/ventes", [sys.executable, "-m", "agent.managed_worker"], Path("/srv"), {}, False) is None
    head.discard("ventes")
    assert resolved == []  # no path resolved on the owner's loop nor on the router's request


def test_the_launch_says_how_long_it_held_the_router(pole, caplog):
    import logging
    import re
    pole.write_config(ON)
    with caplog.at_level(logging.INFO, logger=head.__name__):
        process = head.launch("ventes")
    assert re.search(rf"worker head start: ventes launched \(pid {process.pid}\) in \d+\.\d{{3}} s", caplog.text)
