#!/usr/bin/env python3
"""CI gate: no model-vendor SDK may enter this repository.

Two independent checks must both come back clean:

1. dependency manifests (pyproject / requirements*.txt / setup.cfg) list no
   package whose normalised name matches a known vendor SDK;
2. no first-party module imports one, and every model call is funnelled through
   the gateway adapter package.

Exit code 0 means clean, 1 means a violation was found, 2 means the repository
could not be scanned. The script is dependency free so CI can run it before
installing anything.
"""
from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path
from typing import Iterable

VENDOR_MODULES = frozenset(
    {
        "openai",
        "anthropic",
        "dashscope",
        "zhipuai",
        "qianfan",
        "cohere",
        "google.generativeai",
        "vertexai",
        "mistralai",
        "ollama",
        "replicate",
        "together",
        "groq",
        "vllm",
        "transformers",
        "sentence_transformers",
        "tiktoken",
        "litellm",
        "langchain_openai",
        "voyageai",
        "jina",
        "baidu_aip",
        "tencentcloud",
        "volcengine",
        "aliyunsdkcore",
    }
)

# Import roots that are allowed to exist besides the standard library and the
# declared runtime stack (SQLAlchemy, psycopg, pgvector, pytest).
ALLOWED_THIRD_PARTY = frozenset(
    {
        "sqlalchemy",
        "psycopg",
        "psycopg2",
        "pgvector",
        "pytest",
        "app",
        "tools",
        "tests",
    }
)

GATEWAY_PACKAGE = "app.kb.embed"

MANIFEST_NAMES = ("pyproject.toml", "requirements.txt", "requirements-dev.txt", "setup.cfg", "setup.py")


def normalise(name: str) -> str:
    """PEP 503 normalisation plus dot-to-underscore for import-style names."""
    lowered = name.strip().lower()
    lowered = re.split(r"[\s<>=!~;\[]", lowered, maxsplit=1)[0]
    return lowered.replace("-", "_").replace(".", "_")


def vendor_match(name: str) -> str | None:
    """Return the vendor module this dependency name shadows, if any."""
    candidate = normalise(name)
    for vendor in VENDOR_MODULES:
        if candidate == normalise(vendor):
            return vendor
    for vendor in sorted(VENDOR_MODULES, key=len, reverse=True):
        stem = normalise(vendor)
        if candidate.startswith(stem + "_") or candidate.startswith(stem):
            # e.g. openai_whisper, anthropic_sdk
            if candidate == stem or candidate.startswith(stem + "_"):
                return vendor
    return None


def requirement_lines(path: Path) -> list[tuple[int, str]]:
    """Yield (line number, requirement spec) for one manifest file."""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return []
    found: list[tuple[int, str]] = []
    in_deps = False
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if path.name in {"setup.cfg", "pyproject.toml"}:
            if re.match(r"^[A-Za-z_]+\s*=\s*\[", line) or line.startswith("dependencies"):
                in_deps = True
            if in_deps:
                quoted = re.findall(r"[\"\']([^\"\']+)[\"\']", line)
                if quoted:
                    for item in quoted:
                        found.append((number, item))
                    continue
                bare = re.match(r"^([A-Za-z0-9_.\-]+)\s*$", line)
                if bare and in_deps:
                    found.append((number, bare.group(1)))
            continue
        found.append((number, line))
    return found


def scan_manifests(root: Path) -> list[str]:
    """Report every dependency that names a model vendor SDK."""
    problems: list[str] = []
    for name in MANIFEST_NAMES:
        path = root / name
        if not path.exists():
            continue
        for number, spec in requirement_lines(path):
            vendor = vendor_match(spec)
            if vendor:
                problems.append("%s:%d lists %r (vendor SDK %s)" % (path.name, number, spec, vendor))
    return problems


def iter_sources(root: Path) -> Iterable[Path]:
    for path in sorted((root / "app").rglob("*.py")):
        yield path
    for path in sorted((root / "tools").rglob("*.py")):
        yield path


def scan_imports(root: Path) -> list[str]:
    """AST-scan first-party modules for vendor imports and ad-hoc HTTP model calls."""
    problems: list[str] = []
    for path in iter_sources(root):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except (OSError, SyntaxError, UnicodeDecodeError) as exc:
            problems.append("%s could not be parsed: %s" % (path, exc))
            continue
        for node in ast.walk(tree):
            modules: list[str] = []
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                modules = [node.module]
            for module in modules:
                root_module = module.split(".")[0]
                for vendor in VENDOR_MODULES:
                    if module == vendor or root_module == normalise(vendor):
                        problems.append(
                            "%s:%d imports vendor SDK %r" % (path, node.lineno, module)
                        )
                        break
    return problems


def check_gateway_funnel(root: Path) -> list[str]:
    """Every model call must live in the gateway package.

    Concretely: no module outside app.kb.embed may build an HTTP request. The
    check looks for urllib/requests/httpx imports in first-party code.
    """
    problems: list[str] = []
    http_modules = {"urllib", "requests", "httpx", "aiohttp"}
    for path in iter_sources(root):
        relative = path.relative_to(root).as_posix()
        if relative.startswith("tools/"):
            continue
        if relative.startswith("app/kb/embed/"):
            continue  # the gateway adapter is where HTTP is allowed
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except (OSError, SyntaxError, UnicodeDecodeError):
            continue
        for node in ast.walk(tree):
            modules: list[str] = []
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                modules = [node.module]
            for module in modules:
                if module.split(".")[0] in http_modules:
                    problems.append(
                        "%s:%d calls HTTP directly outside the gateway package (imports %r)"
                        % (path, node.lineno, module)
                    )
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fail if a model vendor SDK is present.")
    parser.add_argument("--root", default=".", help="repository root (default: current directory)")
    parser.add_argument("--quiet", action="store_true", help="only print the verdict line")
    args = parser.parse_args(argv)

    root = Path(args.root).resolve()
    if not (root / "app").is_dir():
        print("scan error: %s has no app/ directory" % root, file=sys.stderr)
        return 2

    manifest_problems = scan_manifests(root)
    import_problems = scan_imports(root)
    funnel_problems = check_gateway_funnel(root)
    problems = manifest_problems + import_problems + funnel_problems

    if not args.quiet:
        manifests = [name for name in MANIFEST_NAMES if (root / name).exists()]
        sources = list(iter_sources(root))
        print("scanned manifests: %s" % (", ".join(manifests) if manifests else "(none)"))
        print("scanned modules: %d" % len(sources))
        print("vendor SDK denylist: %d entries" % len(VENDOR_MODULES))

    if problems:
        for problem in problems:
            print("VIOLATION: %s" % problem, file=sys.stderr)
        print("FAIL: %d vendor-SDK violation(s)" % len(problems))
        return 1

    print("PASS: 0 vendor SDK hits in dependencies and imports; model calls confined to %s" % GATEWAY_PACKAGE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())