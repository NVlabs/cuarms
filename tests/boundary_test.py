# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""The cuarms import boundary: every first-party module a cuarms module reaches is in ALLOWED.

A module reaches a first-party (`schedulestream`, `roboballet`) module when importing it alone,
in a fresh interpreter, loads that module, or when its source names it: in any import statement
(function-level ones included, `from pkg import submodule` resolved to the submodule) or as a
string literal passed to `importlib.import_module` / `__import__`. Edges are compared by full
module name and must equal ALLOWED exactly: a new edge fails, and so does a listed edge that no
longer exists, so the table only shrinks.
"""
import ast
import importlib.util
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import cuarms

FIRST_PARTY = ("schedulestream", "roboballet")
SOURCE = Path(cuarms.__file__).resolve().parent

ALLOWED: dict[str, set[str]] = {}  # cuarms imports nothing first-party

_LOADED = """
import json, sys
before = set(sys.modules)
__import__(sys.argv[1])
print(json.dumps(sorted(set(sys.modules) - before)))
"""
_IMPORTERS = {"import_module", "__import__"}


def module_of(name: str) -> str | None:
    """The first-party module a dotted import name refers to (its longest prefix that is a
    module or package on disk), or None outside the first party."""
    parts = name.split(".")
    if parts[0] not in FIRST_PARTY:
        return None
    spec = importlib.util.find_spec(parts[0])  # a top-level lookup imports nothing
    if spec is None:  # not installed (cuarms alone): the name is the edge, unresolved
        return name
    directory, found = Path(spec.origin).parent, parts[0]
    for part in parts[1:]:
        if (directory / part / "__init__.py").exists():
            directory, found = directory / part, f"{found}.{part}"
            continue
        if any(directory.glob(f"{part}.py*")) or any(directory.glob(f"{part}.*.so")):
            found = f"{found}.{part}"
        break
    return found


def module_paths() -> dict[str, Path]:
    paths = {}
    for path in sorted(SOURCE.rglob("*.py*")):
        if path.suffix in (".py", ".pyx") and "__pycache__" not in path.parts:
            parts = path.relative_to(SOURCE.parent).with_suffix("").parts
            paths[".".join(parts[:-1] if parts[-1] == "__init__" else parts)] = path
    return paths


def loaded(module: str) -> set[str]:
    """First-party modules that importing `module` alone loads."""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    out = subprocess.run([sys.executable, "-c", _LOADED, module], capture_output=True, text=True, env=env)
    assert out.returncode == 0, f"importing {module} failed:\n{out.stderr[-2000:]}"
    return {name for name in json.loads(out.stdout.splitlines()[-1]) if name.split(".")[0] in FIRST_PARTY}


def named(path: Path) -> set[str]:
    """First-party modules that `path`'s import statements and import calls name."""
    if path.suffix != ".py":
        return set()
    names = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            names += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            names += [f"{node.module}.{alias.name}" for alias in node.names]
        elif isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant):
            function = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", None)
            if function in _IMPORTERS and isinstance(node.args[0].value, str):
                names.append(node.args[0].value)
    return {module_of(name) for name in names} - {None}


def test_first_party_edges_equal_the_allow_list():
    paths = module_paths()
    with ThreadPoolExecutor(8) as pool:
        eager = dict(zip(paths, pool.map(loaded, paths)))
    edges = {(module, target) for module, path in paths.items()
             for target in eager[module] | named(path)}
    allowed = {(module, target) for module, targets in ALLOWED.items() for target in targets}
    new, stale = sorted(edges - allowed), sorted(allowed - edges)
    assert not new and not stale, (
        "cuarms first-party import edges differ from ALLOWED\n"
        + "".join(f"  new:   {module} -> {target}\n" for module, target in new)
        + "".join(f"  stale: {module} -> {target}\n" for module, target in stale))


def test_named_modules_resolve_short_names_and_import_calls(tmp_path):
    for package in FIRST_PARTY:  # resolution walks their installed sources
        pytest.importorskip(package)
    source = tmp_path / "probe.py"
    source.write_text(
        "import schedulestream\n"
        "from schedulestream import applications\n"
        "from schedulestream.language.problem import Problem\n"
        "import importlib\n"
        "importlib.import_module('schedulestream.algorithm.search')\n"
        "__import__('roboballet.core.robot')\n"
        "import numpy, cuarms.world\n")
    assert named(source) == {
        "schedulestream",
        "schedulestream.applications",
        "schedulestream.language.problem",
        "schedulestream.algorithm.search",
        "roboballet.core.robot",
    }
