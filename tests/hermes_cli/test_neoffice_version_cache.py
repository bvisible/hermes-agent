# //// Neoffice — added file (no upstream equivalent): the tests of the per-checkout version cache of a worker (#3081).
"""The version cache (hermes_cli/neoffice_version_cache.py): a worker reads the value of the last git walk back for one git call.

Played on a real throwaway git repository (no mock of git: the cache is only worth what it says about a real HEAD). Switched off, the
cache does nothing and get_version_info makes exactly the git calls it made before; switched on, what it serves is EQUAL to a fresh walk,
and anything that could make it wrong (a new commit, a dirty tree, a file that is not ours, a dataclass that changed) is a miss."""
import dataclasses
import json
import subprocess
import threading

import pytest

from hermes_cli import neoffice_version_cache as cache
from hermes_cli import version_info as vi


def git(repo, *args):
    subprocess.run(['git', '-C', str(repo), '-c', 'user.name=t', '-c', 'user.email=t@example.test', *args],
                   check=True, capture_output=True, text=True)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    path = tmp_path / 'checkout'
    path.mkdir()
    git(path, 'init', '-q', '-b', 'main')
    (path / 'a.txt').write_text('1')
    git(path, 'add', 'a.txt')
    git(path, 'commit', '-q', '-m', 'one')
    git(path, 'tag', 'v1.2.3')
    (path / 'a.txt').write_text('2')
    git(path, 'commit', '-q', '-am', 'two')
    monkeypatch.setattr(vi, '_resolve_repo_dir', lambda: path)
    monkeypatch.setattr(vi, '_stamp_or_none', lambda: None)
    vi._reset_version_info_cache()
    monkeypatch.setattr(cache, '_enabled', False)
    yield path
    vi._reset_version_info_cache()


def counting_git(monkeypatch):
    calls = []
    real = subprocess.run

    def run(cmd, *args, **kwargs):
        if cmd and cmd[0] == 'git':
            calls.append(tuple(cmd[1:]))
        return real(cmd, *args, **kwargs)
    monkeypatch.setattr(vi.subprocess, 'run', run)
    return calls


def walk(repo):
    return vi._git_version_info(repo)


def cache_file(repo):
    return repo / '.git' / cache.CACHE_NAME


def test_off_nothing_is_written_and_git_is_walked_as_before(repo, monkeypatch):
    calls = counting_git(monkeypatch)
    vi._git_version_info(repo)
    baseline = list(calls)
    calls.clear()
    info = vi.get_version_info()
    assert calls == baseline and len(baseline) >= 5            # the same git calls, in the same order, as the walk of upstream
    assert info == walk(repo) and not cache_file(repo).exists()
    assert cache.read(repo) is None and cache.is_enabled() is False


def test_on_the_first_walk_is_kept_and_the_next_worker_reads_it_with_one_git_call(repo, monkeypatch):
    cache.enable()
    first = vi.get_version_info()
    assert first == walk(repo) and cache_file(repo).is_file()
    vi._reset_version_info_cache()                            # the next worker: a new interpreter
    calls = counting_git(monkeypatch)
    second = vi.get_version_info()
    assert calls == [('rev-parse', 'HEAD')]
    assert second == first
    assert (second.derived_version, second.base_version, second.display_version) == (first.derived_version, '1.2.3', first.display_version)
    assert [getattr(second, f.name) for f in dataclasses.fields(second)] == [getattr(first, f.name) for f in dataclasses.fields(first)]


def test_on_a_new_commit_is_a_miss_and_the_file_follows(repo):
    cache.enable()
    old = vi.get_version_info()
    (repo / 'a.txt').write_text('3')
    git(repo, 'commit', '-q', '-am', 'three')
    vi._reset_version_info_cache()
    new = vi.get_version_info()
    assert new.commit != old.commit and new.distance == old.distance + 1 and new == walk(repo)
    assert json.loads(cache_file(repo).read_text())['info']['commit'] == new.commit


def test_a_dirty_tree_is_never_written(repo):
    (repo / 'a.txt').write_text('edited, not committed')
    cache.enable()
    info = vi.get_version_info()
    assert info.dirty is True and not cache_file(repo).exists()


def test_a_dirty_value_in_the_file_is_refused(repo):
    cache.enable()
    vi.get_version_info()
    data = json.loads(cache_file(repo).read_text())
    data['info']['dirty'] = True
    cache_file(repo).write_text(json.dumps(data))
    assert cache.read(repo) is None


def edit(repo, change):
    data = json.loads(cache_file(repo).read_text())
    change(data)
    cache_file(repo).write_text(json.dumps(data))


@pytest.mark.parametrize('label,change', [
    ('another schema', lambda d: d.update(schema=2)),
    ('a field more', lambda d: d['info'].update(surprise=1)),
    ('a field less', lambda d: d['info'].pop('commit_date')),
    ('a commit that is not HEAD', lambda d: d['info'].update(commit='0' * 40)),
    ('a number for a text', lambda d: d['info'].update(base_version=7)),
    ('a text for a number', lambda d: d['info'].update(distance='3')),
    ('a negative distance', lambda d: d['info'].update(distance=-1)),
    ('an empty base version', lambda d: d['info'].update(base_version='')),
    ('another source', lambda d: d['info'].update(source='docker')),
    ('a distribution', lambda d: d['info'].update(distribution='nix')),
    ('no info', lambda d: d.pop('info')),
    ('a list for the info', lambda d: d.update(info=[1])),
])
def test_a_file_that_is_not_ours_is_a_miss_and_the_walk_answers(repo, label, change):
    cache.enable()
    first = vi.get_version_info()
    edit(repo, change)
    vi._reset_version_info_cache()
    assert cache.read(repo) is None, label
    assert vi.get_version_info() == first, label


@pytest.mark.parametrize('content', ['', '{', '[]', 'null', '"text"', '\x00\x01', '{"schema": 1}'])
def test_a_broken_file_is_a_miss(repo, content):
    cache.enable()
    first = vi.get_version_info()
    cache_file(repo).write_text(content)
    vi._reset_version_info_cache()
    assert vi.get_version_info() == first


def test_a_dataclass_that_changed_upstream_is_a_miss(repo, monkeypatch):
    cache.enable()
    vi.get_version_info()

    @dataclasses.dataclass(frozen=True)
    class Newer(vi.VersionInfo):
        added_upstream: str = 'x'
    monkeypatch.setattr(vi, 'VersionInfo', Newer)
    assert cache.read(repo) is None


def test_no_git_or_a_git_that_times_out_is_a_miss_not_an_error(repo, monkeypatch):
    cache.enable()
    first = vi.get_version_info()
    monkeypatch.setattr(vi, '_run_git', lambda *args, **kwargs: None)   # what _run_git returns on a timeout or a missing binary
    assert cache.read(repo) is None
    assert first.commit


def test_a_detached_head_reads_and_writes_like_any_other(repo):
    git(repo, 'checkout', '-q', '--detach', 'HEAD')
    cache.enable()
    first = vi.get_version_info()
    assert first.branch is None and cache_file(repo).is_file()
    vi._reset_version_info_cache()
    assert vi.get_version_info() == first


def test_a_checkout_without_a_git_directory_has_no_cache(tmp_path):
    cache.enable()
    before = sorted(p.name for p in tmp_path.iterdir())     # the suite's own conftest may have put its home here
    try:
        assert cache.read(tmp_path) is None
        cache.write(tmp_path, vi.VersionInfo('1.2.3', '1.2.3+1', 1, 'a' * 40, 'main', 'git', False, 1))
        assert sorted(p.name for p in tmp_path.iterdir()) == before
    finally:
        cache._enabled = False


def test_a_dot_git_that_is_a_file_has_no_cache(tmp_path):
    (tmp_path / '.git').write_text('gitdir: /elsewhere')
    cache.enable()
    before = sorted(p.name for p in tmp_path.iterdir())
    try:
        assert cache.read(tmp_path) is None
        cache.write(tmp_path, vi.VersionInfo('1.2.3', '1.2.3+1', 1, 'a' * 40, 'main', 'git', False, 1))
        assert sorted(p.name for p in tmp_path.iterdir()) == before and (tmp_path / '.git').read_text() == 'gitdir: /elsewhere'
    finally:
        cache._enabled = False


def test_a_git_directory_that_cannot_be_written_costs_nothing(repo, monkeypatch):
    cache.enable()

    def refused(*args, **kwargs):
        raise PermissionError('read-only')
    monkeypatch.setattr(cache.tempfile, 'mkstemp', refused)
    assert vi.get_version_info() == walk(repo)
    assert not cache_file(repo).exists()


def test_two_workers_writing_together_leave_one_valid_file_and_no_temporary(repo):
    cache.enable()
    info = walk(repo)
    threads = [threading.Thread(target=cache.write, args=(repo, info)) for _ in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert cache.read(repo) == info
    assert sorted(p.name for p in (repo / '.git').glob('.neoffice-version-cache.*')) == []


def test_the_file_is_not_a_change_of_the_checkout(repo):
    cache.enable()
    vi.get_version_info()
    status = subprocess.run(['git', '-C', str(repo), 'status', '--porcelain'], capture_output=True, text=True).stdout
    assert status == ''


def timing_out_tag(monkeypatch):
    """The `git tag` of ONE worker times out on a loaded box: `_run_git` answers None, as it does for a timeout."""
    real = vi._run_git

    def run(repo_dir, *args):
        return None if args[:1] == ('tag',) else real(repo_dir, *args)
    monkeypatch.setattr(vi, '_run_git', run)
    return real


def test_a_degraded_walk_is_not_kept_and_the_next_worker_walks_again(repo, monkeypatch):
    """Reviewer, pass 2, R1: a `git tag` that timed out for the first worker must not give `unknown` to the workers after it."""
    cache.enable()
    real = timing_out_tag(monkeypatch)
    first = vi.get_version_info()
    assert first.base_version == 'unknown' and first.distance is None   # the first worker got a degraded value, as it always could
    assert not cache_file(repo).exists()                                # ... and it was not kept
    monkeypatch.setattr(vi, '_run_git', real)                           # the next workers have a git that answers
    vi._reset_version_info_cache()
    second = vi.get_version_info()
    assert second.base_version == '1.2.3' and second.distance == 1 and second == walk(repo)
    assert cache_file(repo).is_file()
    vi._reset_version_info_cache()
    assert vi.get_version_info() == second                              # and the third one reads the good value


@pytest.mark.parametrize('field,value', [('base_version', 'unknown'), ('distance', None)])
def test_a_degraded_value_found_in_the_file_is_a_miss(repo, field, value):
    cache.enable()
    first = vi.get_version_info()
    edit(repo, lambda d: d['info'].update({field: value}))
    vi._reset_version_info_cache()
    assert cache.read(repo) is None
    assert vi.get_version_info() == first


def test_write_refuses_a_degraded_walk_whatever_its_other_fields(repo):
    cache.enable()
    for base, distance in (('unknown', 3), ('1.2.3', None), ('unknown', None)):
        cache.write(repo, vi.VersionInfo(base, 'x', distance, 'a' * 40, 'main', 'git', False, 1))
        assert not cache_file(repo).exists(), (base, distance)
