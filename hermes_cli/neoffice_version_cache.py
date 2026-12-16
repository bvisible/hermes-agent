# //// Neoffice — added file (no upstream equivalent): a per-checkout cache of the git walk behind get_version_info (#3081).
"""The version value of a source checkout, kept in a file of the checkout's own ``.git`` so a worker does not walk git at every start.

Every session of a pole runs in a NEW interpreter, and ``hermes_cli.version_info.get_version_info`` walks git for it (seven processes,
about 0.35 s on a large clone) only to name the User-Agent of its first request. With this cache switched on, the value of the last
walk is read back for the price of ONE git call (``rev-parse HEAD``, the check the install stamp reader makes too).

Per process: nothing here runs until ``enable()`` is called, which every worker does at its start since 16.12.2026 (no feature
key, rule N4 of the Nora chantier; agent/managed_worker.py apply_startup_settings). In a process that never calls it (the owner,
the command line), ``read`` and ``write`` return at once.

What makes a cached value wrong is refused, never served: the file must be the schema this code writes; its fields must be EXACTLY those
of ``VersionInfo`` (an upstream change of the dataclass is a miss, not a guess); its commit must be the checkout's HEAD now; it is never
written for a dirty tree or a source that is not git. The file lives in the checkout's ``.git`` (git ignores it, ``reset --hard`` does
not touch it, a replaced checkout drops it) and is written atomically under a name of its own. A tag fetched later that points at an
ancestor of HEAD does not change HEAD, so it is seen at the next commit, not before: the version a worker puts in a User-Agent may lag a
tag by one update, never name a commit that is not the one it runs. The same holds for what else a cached value freezes until HEAD
moves: the branch name (a checkout switched to another branch at the same commit) and `dirty`, which is always False here (a dirty tree
is never cached, and one that becomes dirty later still reads clean); no reader of either runs in a worker.

A DEGRADED walk is neither written nor served: `base_version == 'unknown'` or `distance is None` (a `git tag` that timed out on a
loaded box, for one worker) would otherwise hand `unknown` to every later worker until HEAD moves (reviewer, pass 2, R1).
"""
import dataclasses
import json
import os
import tempfile
from pathlib import Path

CACHE_NAME = 'neoffice-version-cache.json'
SCHEMA = 1
_enabled = False


def enable():
    global _enabled
    _enabled = True


def is_enabled():
    return _enabled


def _degraded(base_version, distance):
    """A walk whose release could not be read: a tagless checkout, or a `git tag` / `git describe` that failed or timed out."""
    return base_version == 'unknown' or distance is None


def _cache_file(repo_dir):
    git_dir = Path(repo_dir) / '.git'
    return git_dir / CACHE_NAME if git_dir.is_dir() else None  # a worktree or submodule has a `.git` file: no cache there


def _plausible(info, fields):
    """The values have the types the dataclass declares; a file edited by hand or by another version is a miss."""
    if set(info) != fields:
        return False
    strings = ('base_version', 'derived_version', 'commit', 'source')
    optional_strings = ('branch',)
    if any(not isinstance(info[name], str) or not info[name] for name in strings):
        return False
    if any(info[name] is not None and not isinstance(info[name], str) for name in optional_strings):
        return False
    if info['dirty'] is not False or info['source'] != 'git' or info['distribution'] is not None:
        return False
    if _degraded(info['base_version'], info['distance']):
        return False
    for name in ('distance', 'commit_date'):
        value = info[name]
        if value is not None and (type(value) is not int or value < 0):
            return False
    return True


def read(repo_dir):
    """The ``VersionInfo`` cached for this checkout's CURRENT HEAD, or None (switched off, no file, any doubt).

    Never raises: get_version_info is called from everywhere, and a cache that fails must cost the walk, not the caller."""
    if not _enabled:
        return None
    try:
        return _read(repo_dir)
    except Exception:  # noqa: BLE001 — see above
        return None


def _read(repo_dir):
    from hermes_cli.version_info import VersionInfo, _run_git
    path = _cache_file(repo_dir)
    if path is None:
        return None
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    info = data.get('info') if isinstance(data, dict) else None
    if not isinstance(data, dict) or data.get('schema') != SCHEMA or not isinstance(info, dict):
        return None
    if not _plausible(info, {field.name for field in dataclasses.fields(VersionInfo)}):
        return None
    head = _run_git(Path(repo_dir), 'rev-parse', 'HEAD')
    if not head or head != info['commit']:
        return None
    try:
        return VersionInfo(**info)
    except TypeError:
        return None


def write(repo_dir, info):
    """Keep ``info`` (the result of a git walk) for the next worker, when it is worth keeping and the checkout lets us."""
    if not _enabled or info.source != 'git' or info.dirty or not info.commit or _degraded(info.base_version, info.distance):
        return
    path = _cache_file(repo_dir)
    if path is None:
        return
    temporary = None
    try:
        payload = json.dumps({'schema': SCHEMA, 'info': dataclasses.asdict(info)}, sort_keys=True)
        handle, temporary = tempfile.mkstemp(dir=str(path.parent), prefix='.neoffice-version-cache.', suffix='.tmp')
        with os.fdopen(handle, 'w', encoding='utf-8') as out:
            out.write(payload)
        os.replace(temporary, path)
        temporary = None
    except (OSError, TypeError, ValueError):
        pass  # a cache that cannot be written is a cache that is not there: the walk already gave the answer
    finally:
        if temporary is not None:
            try:
                os.unlink(temporary)
            except OSError:
                pass
