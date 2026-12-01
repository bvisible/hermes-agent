# //// Neoffice — added file (no upstream equivalent): the worker of a pole launched when the chat router picks the pole (neoffice-maintenance#3574).
"""The worker interpreter of a pole, launched as soon as the chat router has picked the pole, thrown away if no task takes it.

Every task of a pole runs in a NEW interpreter (``python -m agent.managed_worker``) that its owner spawns at admission; it spends
about 1.4 s importing third-party SDKs before its first model request. Between the router's choice of a pole and that spawn, the
router waits for the fast path, creates the task, and the dispatcher and the worker client bring it to the owner: 0.64 s in the
median on the night bench of 30.11 (p10 0.29 s, p90 1.21 s). Launched at the router's choice, the interpreter does that import
meanwhile. Chosen on 01.12 over a permanent spare per pole (#870, refused 10.11): one launch per turn, nothing kept running.

Where the pole's config says ``neoffice: {worker_head_start: true}`` (site key ``hermes_worker_head_start``, written by the devops
sync, off by default):
  * ``launch(pole)``: the router has picked the pole. The interpreter is started exactly as the owner starts a worker (same argv,
    cwd, environment, pipes and session) plus ``HERMES_MANAGED_WORKER_PRELOAD=1``, which it removes at once: it imports third-party
    SDKs only (never a module of this tree before its adoption, the upstream rule), says hello and waits for its bootstrap frame. One
    per pole at a time.
  * ``take(...)``: the owner is about to spawn a worker for this pole. It gets the launched process when it is alive and was started
    with the very argv, cwd, environment and stderr mode the owner computes now; otherwise the launch is closed and the owner spawns
    as before. The owner's identity check of the hello (pid, birth, descent from the handle) is unchanged.
  * ``discard(pole)``: the fast path answered this turn. A launch nobody takes is also closed LIFETIME_S after it started; a launch
    the owner took is never closed here: it is the task's worker.
Neither ``take`` nor ``discard`` ever raises, and with nothing launched (always so when off) both return before any work.
A launch thrown away leaves nothing: it is closed with the owner's own closing of a worker (group terminated, waited, killed), it never
creates a task, and it writes nothing (it has no bootstrap, and its stderr reaches the profile's log only once an owner takes it).
The closing runs on a thread of its own (it may wait seconds): never on the router's request nor on the owner's event loop.
Off, ``launch`` returns before reading anything else and ``take`` finds nothing: the owner spawns exactly as before.
"""
import hashlib
import json
import logging
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

logger = logging.getLogger(__name__)

FLAG = "worker_head_start"
PRELOAD_ENV = "HERMES_MANAGED_WORKER_PRELOAD"
LIFETIME_S = 20.0
WORKER_ARGV = ("-m", "agent.managed_worker")

_lock = threading.Lock()
_launched = {}  # resolved profile home -> _Launch
_config_cache = {}  # config.yaml path -> ((mtime_ns, size), flag)


class _Launch:
    __slots__ = ("born", "pole", "process", "spec")

    def __init__(self, process, spec, pole):
        self.process, self.spec, self.born, self.pole = process, spec, time.monotonic(), pole


def _key(home):
    return str(Path(str(home)).resolve())


def flag_on(home):
    """True when the pole's config.yaml says ``neoffice: {worker_head_start: true}`` (the boolean True only); read again on change."""
    path = Path(str(home)) / "config.yaml"
    try:
        stat = path.stat()
        stamp = (stat.st_mtime_ns, stat.st_size)
        cached = _config_cache.get(str(path))
        if cached and cached[0] == stamp:
            return cached[1]
        import yaml
        with open(path, encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
    except Exception:  # no readable config: off
        return False
    section = config.get("neoffice") if isinstance(config, dict) else None
    on = isinstance(section, dict) and section.get(FLAG) is True
    _config_cache[str(path)] = (stamp, on)
    return on


def spec_of(argv, cwd, env, stderr_piped):
    """The digest of what a spawn is: argv, cwd, the environment (the process's own when None) and the stderr mode."""
    environ = dict(os.environ) if env is None else dict(env)
    environ.pop(PRELOAD_ENV, None)
    payload = json.dumps([list(argv), str(cwd), sorted(environ.items()), bool(stderr_piped)], separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _pole_home(pole):
    """The pole's profile home, resolved: the owner's authority carries ``profile_id=str(home.resolve())`` (gateway/run_runtime.py)."""
    from hermes_cli.profiles import normalize_profile_name, resolve_profile_env
    return Path(resolve_profile_env(normalize_profile_name(pole))).resolve()


def _owner_spawn_spec(home):
    """What the owner would spawn for this profile now (gateway/…_managed_worker.py, _spawn_registered_worker)."""
    from types import SimpleNamespace
    from gateway import session_managed_worker as managed
    from gateway.session_managed_worker_log import worker_log_path
    env = managed._worker_env(SimpleNamespace(profile_id=str(home)))
    cwd = Path(managed.__file__).resolve().parents[1]
    return [sys.executable, *WORKER_ARGV], cwd, env, worker_log_path(str(home)) is not None


def launch(pole):
    """The router has picked ``pole``: start its worker interpreter now, when the pole's flag is on and none is running for it.
    Never raises; its log line says how long it held the router's request."""
    begun = time.monotonic()
    try:
        home = _pole_home(pole)
        if not flag_on(home):
            return None
        key = _key(home)
        with _lock:
            current = _launched.get(key)
            if current is not None and current.process.poll() is None:
                return None
        argv, cwd, env, stderr_piped = _owner_spawn_spec(home)
        from gateway.session_managed_worker import WORKER_POPEN
        child_env = dict(os.environ) if env is None else dict(env)
        child_env[PRELOAD_ENV] = "1"
        process = subprocess.Popen(argv, cwd=cwd, stdin=subprocess.PIPE, env=child_env, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE if stderr_piped else subprocess.DEVNULL, **WORKER_POPEN)
        started = _Launch(process, spec_of(argv, cwd, env, stderr_piped), pole)
        with _lock:
            previous = _launched.get(key)
            _launched[key] = started
        if previous is not None:
            _dispose(previous)
        timer = threading.Timer(LIFETIME_S, _expire, args=(key, started))
        timer.daemon = True
        try:
            timer.start()
        except Exception:  # no lifetime for it: it is not kept
            with _lock:
                if _launched.get(key) is started:
                    del _launched[key]
            _kill(started)
            raise
        logger.info("worker head start: %s launched (pid %s) in %.3f s", pole, process.pid, time.monotonic() - begun)
        return process
    except Exception as exc:  # a launch that fails costs the turn nothing: the owner spawns as before
        logger.warning("worker head start: %s not launched: %s", pole, exc)
        return None


def take(profile_id, argv, cwd, env, stderr_piped):
    """The owner is spawning a worker for ``profile_id``: the launched process when it matches, else None (and it is closed).
    Never raises: whatever goes wrong here, the owner spawns as before."""
    if not _launched:  # nothing launched (always so when off): no lock taken, no path resolved on the owner's loop
        return None
    try:
        return _take(profile_id, argv, cwd, env, stderr_piped)
    except Exception as exc:
        logger.warning("worker head start: take failed, the owner spawns as before: %s", exc)
        return None


def _take(profile_id, argv, cwd, env, stderr_piped):
    key = _key(profile_id)
    with _lock:
        started = _launched.pop(key, None)
    if started is None:
        return None
    if started.process.poll() is not None or started.spec != spec_of(argv, cwd, env, stderr_piped):
        logger.info("worker head start: %s not taken (%s)", started.pole,
                    "ended" if started.process.poll() is not None else "spawn differs")
        _dispose(started)
        return None
    logger.info("worker head start: %s taken after %.2f s", started.pole, time.monotonic() - started.born)
    return started.process


def discard(pole):
    """The fast path answered: close the launch of ``pole`` if there is one.
    Never raises: the answer is given already, and an error out of here would make the webhook answer a second time."""
    if not _launched:  # nothing launched (always so when off)
        return
    try:
        _discard(pole)
    except Exception as exc:
        logger.warning("worker head start: discard of %s failed: %s", pole, exc)


def _discard(pole):
    key = _key(_pole_home(pole))
    with _lock:
        started = _launched.pop(key, None)
    if started is not None:
        logger.info("worker head start: %s thrown away (the fast path answered)", pole)
        _dispose(started)


def _expire(key, started):
    with _lock:
        if _launched.get(key) is not started:
            return
        _launched.pop(key, None)
    logger.info("worker head start: %s thrown away (not taken within %.0f s)", started.pole, LIFETIME_S)
    _dispose(started)


def _dispose(started):
    """Close ``started`` on a thread of its own: the caller (the router's request, the owner's event loop) never waits for it.
    Never raises: when no thread can start, the launch is killed here (it has no task and no child yet)."""
    try:
        threading.Thread(target=_close, args=(started,), name="worker-head-start-close", daemon=True).start()
    except Exception as exc:
        logger.warning("worker head start: no thread to close pid %s, killed here: %s", started.process.pid, exc)
        _kill(started)


def _kill(started):
    """The last resort: the launched interpreter killed and reaped, waiting a second at most."""
    try:
        started.process.kill()
        started.process.wait(timeout=1)
    except Exception:
        pass


def _close(started):
    """The owner's own closing of a worker: group terminated, waited, killed; pipes closed; the child reaped."""
    try:
        from gateway.session_managed_worker import ManagedWorker
        ManagedWorker(started.process).close()
    except Exception as exc:
        logger.warning("worker head start: closing pid %s failed: %s", started.process.pid, exc)
        try:
            started.process.kill()
            started.process.wait(timeout=5)
        except Exception:
            pass


def close_all():
    """Close every launch (tests, shutdown)."""
    with _lock:
        started = list(_launched.values())
        _launched.clear()
    for one in started:
        _close(one)
