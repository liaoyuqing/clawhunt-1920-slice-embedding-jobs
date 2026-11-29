"""AC4: no model vendor SDK may reach the dependency manifest or the imports,
and every model call must go through the gateway adapter.

The CI script is executed as a subprocess so the test asserts the real exit
code an operator sees, and a reverse case proves the gate actually turns red.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from app.kb.embed.gateway_stub import StubEmbeddingGateway, deterministic_vector

REPO_ROOT = Path(__file__).resolve().parents[1]
CHECKER = REPO_ROOT / "tools" / "check_no_vendor_sdk.py"

VENDOR_PREFIXES = (
    "openai",
    "anthropic",
    "dashscope",
    "zhipuai",
    "qianfan",
    "cohere",
    "mistralai",
    "voyageai",
    "litellm",
)


def _run_checker(root: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(CHECKER), "--root", str(root)],
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_repository_passes_the_vendor_sdk_gate():
    """AC4: the shipped tree scans clean and the script exits 0."""
    completed = _run_checker(REPO_ROOT)
    assert completed.returncode == 0, completed.stderr
    assert "PASS: 0 vendor SDK hits" in completed.stdout
    for prefix in VENDOR_PREFIXES:
        assert prefix not in completed.stderr


def test_dependency_manifests_list_no_vendor_sdk():
    """AC4: pyproject and requirements carry only the runtime stack."""
    import tomllib

    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    deps = pyproject["project"]["dependencies"]
    names = [item.split(">")[0].split("=")[0].split("[")[0].strip().lower() for item in deps]
    assert "sqlalchemy" in names
    for name in names:
        assert not name.startswith(VENDOR_PREFIXES), "vendor SDK %s in pyproject" % name

    requirements = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    for line in requirements:
        stripped = line.split("#")[0].strip().lower()
        if not stripped:
            continue
        assert not stripped.startswith(VENDOR_PREFIXES), "vendor SDK %s in requirements" % stripped


def test_gate_turns_red_when_a_vendor_import_is_added(tmp_path):
    """AC4 reverse case: planting `import openai` makes the gate fail."""
    fixture = tmp_path / "repo"
    shutil.copytree(REPO_ROOT / "app", fixture / "app")
    shutil.copytree(REPO_ROOT / "tools", fixture / "tools")
    shutil.copy(REPO_ROOT / "pyproject.toml", fixture / "pyproject.toml")

    clean = _run_checker(fixture)
    assert clean.returncode == 0, clean.stderr

    offender = fixture / "app" / "kb" / "embed" / "leaky_client.py"
    offender.write_text("import openai\n\nclient = openai.Client()\n", encoding="utf-8")
    dirty = _run_checker(fixture)
    assert dirty.returncode == 1, "the gate must fail on a vendor import"
    assert "VIOLATION" in dirty.stderr
    assert "openai" in dirty.stderr


def test_gate_turns_red_when_a_vendor_dependency_is_added(tmp_path):
    """AC4 reverse case: a vendor requirement fails the manifest scan."""
    fixture = tmp_path / "repo"
    shutil.copytree(REPO_ROOT / "app", fixture / "app")
    shutil.copytree(REPO_ROOT / "tools", fixture / "tools")
    shutil.copy(REPO_ROOT / "pyproject.toml", fixture / "pyproject.toml")
    (fixture / "requirements.txt").write_text("SQLAlchemy>=2.0\nopenai>=1.30\n", encoding="utf-8")

    completed = _run_checker(fixture)
    assert completed.returncode == 1
    assert "openai" in completed.stderr


def test_http_is_confined_to_the_gateway_package(tmp_path):
    """AC4: a stray HTTP client outside app/kb/embed fails the funnel check."""
    fixture = tmp_path / "repo"
    shutil.copytree(REPO_ROOT / "app", fixture / "app")
    shutil.copytree(REPO_ROOT / "tools", fixture / "tools")
    shutil.copy(REPO_ROOT / "pyproject.toml", fixture / "pyproject.toml")

    stray = fixture / "app" / "kb" / "direct_call.py"
    stray.write_text("import httpx\n\ndef call():\n    return httpx.post(\"https://example.invalid/v1/embeddings\")\n", encoding="utf-8")
    completed = _run_checker(fixture)
    assert completed.returncode == 1
    assert "outside the gateway package" in completed.stderr


def test_stub_is_deterministic_and_offline(monkeypatch):
    """AC4: the stub never opens a socket and repeats itself exactly."""
    import socket

    def no_network(*args, **kwargs):
        raise AssertionError("the stub must not open a socket")

    monkeypatch.setattr(socket, "socket", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)

    gateway = StubEmbeddingGateway(dim=32)
    first = gateway.embed_batch(["fictional slice a", "fictional slice b"])
    second = gateway.embed_batch(["fictional slice a", "fictional slice b"])
    assert first == second
    assert len(first) == 2 and len(first[0]) == 32
    assert first[0] != first[1], "different text yields a different vector"
    assert first[0] == deterministic_vector("fictional slice a", 32, "stub-v1")


def test_readme_documents_the_gateway_only_rule():
    """AC4: the operator documentation states the constraint explicitly."""
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8").lower()
    assert "gateway" in readme
    assert "vendor sdk" in readme or "厂商 sdk" in readme
    assert "check_no_vendor_sdk" in readme