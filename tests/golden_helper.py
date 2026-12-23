"""Shared helper for deterministic golden-snapshot assertions in tests."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

GOLDEN_DIR = Path(__file__).resolve().parent / "golden"


def _normalize(obj: Any) -> Any:
    if isinstance(obj, float):
        if math.isnan(obj):
            return None
        if math.isinf(obj):
            return "inf" if obj > 0 else "-inf"
        return round(obj, 8)
    if isinstance(obj, dict):
        return {str(k): _normalize(v) for k, v in sorted(obj.items())}
    if isinstance(obj, (list, tuple)):
        return [_normalize(x) for x in obj]
    return obj


def assert_golden(name: str, data: dict[str, Any]) -> None:
    """Compare ``data`` against ``tests/golden/<name>.json``.

    Set ``UPDATE_GOLDEN=1`` in the environment to create or overwrite the snapshot.
    """
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    path = GOLDEN_DIR / f"{name}.json"
    normalized = _normalize(data)

    if os.environ.get("UPDATE_GOLDEN") == "1" or not path.exists():
        path.write_text(json.dumps(normalized, indent=2, sort_keys=True) + "\n")
        return

    expected = json.loads(path.read_text())
    assert normalized == expected, (
        f"Golden snapshot mismatch for '{name}' ({path}).\n"
        f"Expected: {expected}\n"
        f"Actual:   {normalized}\n"
        "Run with UPDATE_GOLDEN=1 pytest if this change is intentional."
    )
