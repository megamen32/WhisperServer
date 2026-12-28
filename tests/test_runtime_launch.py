"""Runtime gates catch the native-library collision that broke real inference."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

spec = importlib.util.spec_from_file_location("runtime_launcher", Path(__file__).parents[1] / "scripts/runtime.py")
runtime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)


def fake_distribution(root, name, files):
    return SimpleNamespace(metadata={"Name": name}, version="9.20.0", files=files,
                           locate_file=lambda item: root / str(item))


def test_conflicting_cuda_wheels_are_rejected_even_when_versions_resolve(tmp_path):
    shared = "nvidia/cudnn/lib/libcudnn.so.9"
    distributions = [fake_distribution(tmp_path, name, [shared]) for name in
                     ("nvidia-cudnn-cu12", "nvidia-cudnn-cu13")]
    with pytest.raises(RuntimeError, match="owned by both"):
        runtime.installed(distributions)


def test_external_library_symlink_cannot_reintroduce_second_runtime(tmp_path):
    env = tmp_path / "active"
    env.mkdir()
    old = tmp_path / "old.so"
    old.write_bytes(b"old runtime")
    with pytest.raises(RuntimeError, match="outside this runtime"):
        runtime.library_dirs({"nvidia/cudnn/lib/libcudnn.so.9": (old, None)}, env)


def test_changed_lock_cannot_launch_sealed_environment(tmp_path, monkeypatch):
    import json
    monkeypatch.setattr(runtime.sys, "prefix", str(tmp_path))
    expected = {"schema": 1, "python": "3.10.12", "source_revision": "abc",
                "lock_sha256": "old", "packages": {}, "native": {}, "runtime_id": "checked"}
    (tmp_path / runtime.MANIFEST).write_text(json.dumps(expected))
    actual = {key: expected[key] for key in ("schema", "python", "source_revision", "lock_sha256", "packages")}
    actual["lock_sha256"] = "new"
    monkeypatch.setattr(runtime, "inventory", lambda root: (actual, {}))
    with pytest.raises(RuntimeError, match="lock_sha256"):
        runtime.checked_environment(tmp_path)


def test_launcher_discards_foreign_cuda_paths(tmp_path, monkeypatch):
    import json
    monkeypatch.setattr(runtime.sys, "prefix", str(tmp_path))
    expected = {"schema": 1, "python": "3.10.12", "source_revision": "abc",
                "lock_sha256": "lock", "packages": {}, "native": {}, "runtime_id": "checked"}
    (tmp_path / runtime.MANIFEST).write_text(json.dumps(expected))
    actual = {key: expected[key] for key in ("schema", "python", "source_revision", "lock_sha256", "packages")}
    monkeypatch.setattr(runtime, "inventory", lambda root: (actual, {}))
    monkeypatch.setenv("LD_LIBRARY_PATH", "/foreign/old-environment/lib")
    env, _ = runtime.checked_environment(tmp_path)
    assert env["LD_LIBRARY_PATH"] == ""
    assert env["WHISPER_RUNTIME_ID"] == "checked"
    assert env["WHISPER_BUILD_REVISION"] == "abc"


def test_uncommitted_source_cannot_claim_a_sealed_revision(tmp_path):
    import subprocess
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    source = tmp_path / 'main.py'
    source.write_text('version = 1\n')
    subprocess.run(['git', 'add', 'main.py'], cwd=tmp_path, check=True)
    subprocess.run(['git', '-c', 'user.name=Runtime test', '-c', 'user.email=runtime-test@example.invalid',
                    'commit', '-qm', 'fixture'], cwd=tmp_path, check=True)
    assert runtime.source_revision(tmp_path)
    source.write_text('version = 2\n')
    with pytest.raises(RuntimeError, match='uncommitted'):
        runtime.source_revision(tmp_path)


def test_archive_requires_expanded_revision_without_git(tmp_path):
    marker = tmp_path / '.archive-revision'
    marker.write_text('$Format:%H$\n')
    with pytest.raises(RuntimeError, match='revision'):
        runtime.source_revision(tmp_path)
    marker.write_text('a' * 40 + '\n')
    assert runtime.source_revision(tmp_path) == 'a' * 40

@pytest.mark.parametrize('configured,expected', [(None, '17654'), ('17655', '17655')])
def test_provider_port_override(monkeypatch, configured, expected):
    if configured is None:
        monkeypatch.delenv('WHISPER_PROVIDER_PORT', raising=False)
    else:
        monkeypatch.setenv('WHISPER_PROVIDER_PORT', configured)
    monkeypatch.setattr(runtime.sys, 'argv', ['runtime.py', 'provider'])
    monkeypatch.setattr(runtime, 'checked_environment', lambda root: (dict(runtime.os.environ), {}))
    monkeypatch.setattr(runtime.os, 'chdir', lambda root: None)
    calls = []
    monkeypatch.setattr(runtime.os, 'execve', lambda executable, args, env: calls.append(args))
    assert runtime.main() == 0
    assert calls[0][-4:] == ['--host', '127.0.0.1', '--port', expected]


def test_mesh_provider_launch_only_in_worker_mode(monkeypatch):
    monkeypatch.setattr(runtime.sys, 'argv', ['runtime.py', 'mesh-provider', '--port', '9000'])
    monkeypatch.setattr(runtime, 'checked_environment', lambda root: (dict(runtime.os.environ), {}))
    monkeypatch.setattr(runtime.os, 'chdir', lambda root: None)
    calls = []
    monkeypatch.setattr(runtime.os, 'execve', lambda executable, args, env: calls.append((args, env)))
    monkeypatch.delenv('WHISPER_MESH_GIGAAM_WORKER', raising=False)
    assert runtime.main() == 1
    assert calls == []
    monkeypatch.setenv('WHISPER_MESH_GIGAAM_WORKER', '1')
    assert runtime.main() == 0
    args, env = calls[0]
    assert args[-4:] == ['--host', '0.0.0.0', '--port', '9000']
    assert env['CUDABROKER_REQUIRED'] == '1'


def test_runtime_git_pin_is_verified_even_when_package_version_matches(tmp_path, monkeypatch):
    import json
    commit = "8f5a885c19bc2747c2e2eba258fae1c0123e800b"
    lock = tmp_path / "uv.lock"
    lock.write_text('[[package]]\nname = "cudabroker"\nversion = "0.2.2"\n'
                    f'source = {{ git = "https://github.com/megamen32/cudabroker.git?rev={commit}#{commit}" }}\n')
    good = {"url": "https://github.com/megamen32/cudabroker.git",
            "vcs_info": {"vcs": "git", "commit_id": commit, "requested_revision": commit}}
    class Dist:
        def read_text(self, name):
            assert name == "direct_url.json"
            return json.dumps(good)
    monkeypatch.setattr(runtime.metadata, "distribution", lambda name: Dist())
    assert runtime.verified_broker_revision(tmp_path) == commit
    good["vcs_info"]["commit_id"] = "a" * 40
    with pytest.raises(RuntimeError, match="commit"):
        runtime.verified_broker_revision(tmp_path)


def test_runtime_broker_git_receipt_cannot_be_missing(tmp_path, monkeypatch):
    commit = "8f5a885c19bc2747c2e2eba258fae1c0123e800b"
    (tmp_path / "uv.lock").write_text(
        f'[[package]]\nname = "cudabroker"\nversion = "0.2.2"\nsource = {{ git = "https://github.com/megamen32/cudabroker.git?rev={commit}#{commit}" }}\n')
    monkeypatch.setattr(runtime.metadata, "distribution", lambda name: SimpleNamespace(read_text=lambda name: None))
    with pytest.raises(RuntimeError, match="provenance"):
        runtime.verified_broker_revision(tmp_path)


def test_runtime_actual_repo_pin_matches_lock_and_verified_metadata(monkeypatch):
    """Exercise the real candidate manifest/lock, not a fixture lock file."""
    import json
    import re

    root = Path(__file__).parents[1]
    project = (root / "pyproject.toml").read_text()
    pins = re.findall(r'cudabroker @ git\+' + re.escape(runtime.BROKER_REPO)
                      + r'@([0-9a-f]{40})"', project)
    assert len(pins) == 1
    commit = pins[0]
    lock = (root / "uv.lock").read_text()
    assert f'{runtime.BROKER_REPO}?rev={commit}#{commit}' in lock
    assert f'git = "{runtime.BROKER_REPO}?rev={commit}"' in lock
    receipt = {"url": runtime.BROKER_REPO,
               "vcs_info": {"vcs": "git", "commit_id": commit, "requested_revision": commit}}
    monkeypatch.setattr(runtime.metadata, "distribution", lambda name:
                        SimpleNamespace(read_text=lambda key: json.dumps(receipt)))
    assert runtime.verified_broker_revision(root) == commit
    # Same package semver, but either pre-merge branch is not the combined build.
    for old in ("8f5a885c19bc2747c2e2eba258fae1c0123e800b",
                "5e940090d1137584e2874c528940a2078d16112e"):
        assert commit != old
        receipt["vcs_info"]["commit_id"] = old
        with pytest.raises(RuntimeError, match="commit"):
            runtime.verified_broker_revision(root)
