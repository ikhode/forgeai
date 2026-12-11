#!/usr/bin/env python3
"""ForgeAI version consistency gate.

The single source of truth for the framework version is ``ForgeAI.mqh``
(``FORGEAI_VERSION_MAJOR/MINOR/PATCH`` + ``FORGEAI_VERSION_STRING``). Everything
else -- README badge, CHANGELOG heading, SECURITY policy header and the MCP
server constant -- is a *copy*, and copies drift.

This script compares the copies against the header and exits non-zero on any
mismatch, so CI fails instead of shipping documentation that lies.

Usage:
    python tools/ci/check_version.py
    python tools/ci/check_version.py --root C:/path/to/ForgeAI
    python tools/ci/check_version.py --quiet

Exit codes:
    0  every declaration matches the header
    1  at least one mismatch, or a required declaration could not be found
    2  the header itself is missing or malformed
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

SEMVER = r"(\d+\.\d+\.\d+(?:-[0-9A-Za-z]+)*)"

# (label, relative path, regex, description)
DECLARATIONS = [
    ("README.md", "README.md", r"version-" + r"(\d+\.\d+\.\d+(?:--[0-9A-Za-z]+)*)" + r"-", "shields.io version badge"),
    ("CHANGELOG.md", "CHANGELOG.md", r"(?m)^##\s*\[" + SEMVER + r"\]", "newest release heading"),
    ("SECURITY.md", "SECURITY.md", r"\*\*Version:\*\*\s*" + SEMVER, "policy version line"),
    (
        "forgeai_mcp_server.py",
        "tools/mcp/forgeai_mcp_server.py",
        r'FORGEAI_FRAMEWORK_VERSION\s*=\s*"' + SEMVER + r'"',
        "MCP framework version constant",
    ),
]


def read_text(path: Path) -> str:
    """Read UTF-8 tolerating a BOM; the repo writes CRLF on Windows."""
    return path.read_text(encoding="utf-8-sig", errors="replace")


def parse_header(root: Path):
    header = root / "ForgeAI.mqh"
    if not header.is_file():
        print(f"[FAIL] no encuentro {header}")
        return None
    text = read_text(header)

    def grab(name: str):
        m = re.search(r"#define\s+" + name + r"\s+" + r'"?(\d+)"?', text)
        return int(m.group(1)) if m else None

    major = grab("FORGEAI_VERSION_MAJOR")
    minor = grab("FORGEAI_VERSION_MINOR")
    patch = grab("FORGEAI_VERSION_PATCH")
    m_str = re.search(r'#define\s+FORGEAI_VERSION_STRING\s+"' + SEMVER + r'"', text)

    if None in (major, minor, patch) or not m_str:
        print("[FAIL] ForgeAI.mqh no declara FORGEAI_VERSION_MAJOR/MINOR/PATCH/STRING")
        return None

    composed = f"{major}.{minor}.{patch}"
    declared = m_str.group(1)
    if composed != declared and not declared.startswith(composed + "-"):
        print(
            f"[FAIL] ForgeAI.mqh es incoherente: componentes={composed} "
            f"string={declared}"
        )
        return None
    return declared


def main() -> int:
    parser = argparse.ArgumentParser(description="ForgeAI version consistency gate")
    parser.add_argument("--root", default="", help="ForgeAI root (default: two levels above this script)")
    parser.add_argument("--quiet", action="store_true", help="print only failures and the summary")
    args = parser.parse_args()

    root = Path(args.root).resolve() if args.root else Path(__file__).resolve().parents[2]
    if not root.is_dir():
        print(f"[FAIL] raiz inexistente: {root}")
        return 2

    version = parse_header(root)
    if version is None:
        return 2

    failures = 0
    rows = []

    for label, rel, pattern, description in DECLARATIONS:
        path = root / rel
        if not path.is_file():
            rows.append((label, "MISSING FILE", description))
            failures += 1
            continue
        match = re.search(pattern, read_text(path))
        if not match:
            rows.append((label, "PATTERN NOT FOUND", description))
            failures += 1
            continue
        found = match.group(1).replace("--", "-")
        ok = found == version
        rows.append((label, found, description))
        if not ok:
            failures += 1

    width = max(len(r[0]) for r in rows) if rows else 10
    if not args.quiet:
        print(f"ForgeAI version gate - source of truth: ForgeAI.mqh = {version}")
        for label, found, description in rows:
            status = "OK  " if found == version else "FAIL"
            print(f"  [{status}] {label:<{width}} {found:<10} ({description})")

    if failures:
        print(f"VERSION GATE: FAIL ({failures} desajuste(s) frente a {version})")
        return 1

    print(f"VERSION GATE: OK ({version} coherente en {len(rows)} declaraciones)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
