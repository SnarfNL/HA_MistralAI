"""Print the Python requirements of the HA components this integration uses.

pytest-homeassistant-custom-component installs Home Assistant itself, but not
the packages its built-in components need (hassil for conversation, mutagen
for tts, ...). This reads them from the installed HA's own manifests, so each
test matrix leg gets the versions that match its HA version:

    python scripts/component_requirements.py > requirements_components.txt
    pip install -r requirements_components.txt

It also pins the packages in PINNED to the version in HA's
package_constraints.txt (see there).
"""
from __future__ import annotations

import json
from pathlib import Path

import homeassistant.components

ROOTS = [
    "ai_task",
    "assist_pipeline",
    "button",
    "conversation",
    "diagnostics",
    "repairs",
    "stt",
    "tts",
]

# pytest-homeassistant-custom-component patches habluetooth.util in every
# test, but Home Assistant itself only asks for "habluetooth>=4.0" (through
# home-assistant-bluetooth), so pip installs the newest release. habluetooth
# 10 no longer has what the plugin patches, and every test fails in setup.
PINNED = {"habluetooth"}


def _pins(base: Path) -> set[str]:
    """The ``name==version`` lines of PINNED from HA's package constraints."""
    constraints = base.parent / "package_constraints.txt"
    pins: set[str] = set()
    for line in constraints.read_text(encoding="utf-8").splitlines():
        name, sep, _version = line.partition("==")
        if sep and name.strip().lower() in PINNED:
            pins.add(line.strip())
    return pins


def main() -> None:
    base = Path(homeassistant.components.__file__).parent
    seen: set[str] = set()
    requirements: set[str] = set()
    todo = list(ROOTS)
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        manifest = json.loads((base / name / "manifest.json").read_text(encoding="utf-8"))
        requirements.update(manifest.get("requirements", []))
        todo += manifest.get("dependencies", []) + manifest.get("after_dependencies", [])
    requirements |= _pins(base)
    print("\n".join(sorted(requirements)))


if __name__ == "__main__":
    main()
