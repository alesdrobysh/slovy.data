#!/usr/bin/env python3
"""Validate the versioned game data in pobach/data/ and valoshka/data/.

Mirrors the build-time checks slovy.games runs (scripts/validate-data.mjs),
plus Valoshka puzzle structure checks. Run from the repo root:

    python3 tools/validate_data.py
"""

import json
import re
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
POBACH_DATA = ROOT / "pobach" / "data"
VALOSHKA_DATA = ROOT / "valoshka" / "data"
VEC_DIMS = 384

failures = 0
warnings = 0


def fail(msg):
    global failures
    failures += 1
    print(f"  ❌ {msg}")


def warn(msg):
    global warnings
    warnings += 1
    print(f"  ⚠️  {msg}")


def ok(msg):
    print(f"  ✅ {msg}")


def check_pobach():
    print("\n🔍 Побач (pobach/data/)")

    words_path = POBACH_DATA / "words.json"
    vectors_path = POBACH_DATA / "vectors.bin"
    targets_path = POBACH_DATA / "targets.json"

    for p in (words_path, vectors_path, targets_path):
        if not p.exists():
            fail(f"{p.relative_to(ROOT)} is missing")
            return

    words = json.loads(words_path.read_text(encoding="utf-8"))
    if not isinstance(words, list) or len(words) < 1000:
        fail(f"words.json: expected a list of ≥1000 words, got {type(words).__name__}")
        return
    if len(words) != len(set(words)):
        fail("words.json: contains duplicates")
    else:
        ok(f"words.json — {len(words):,} unique words")

    expected = len(words) * VEC_DIMS
    actual = vectors_path.stat().st_size
    if actual != expected:
        fail(f"vectors.bin: {actual:,} bytes, expected {expected:,} ({len(words):,} × {VEC_DIMS})")
    else:
        ok(f"vectors.bin — size matches {len(words):,} × {VEC_DIMS}")

    targets = json.loads(targets_path.read_text(encoding="utf-8"))
    history, pool = targets.get("history"), targets.get("pool")
    if not isinstance(history, dict):
        fail("targets.json: missing 'history' object")
        return
    if not isinstance(pool, list) or not pool:
        fail("targets.json: missing or empty 'pool' array")
        return

    word_set = set(words)
    pool_set = set(pool)
    missing_history = [w for w in history.values() if w not in pool_set]
    if missing_history:
        warn(f"{len(missing_history)} history word(s) missing from pool: {missing_history[:5]}")
    missing_vectors = [w for w in pool_set if w not in word_set]
    if missing_vectors:
        fail(f"{len(missing_vectors)} pool word(s) have no vector: {missing_vectors[:5]}")
    else:
        ok(f"targets.json — {len(history)} in history, {len(pool)} in pool, all pooled words have vectors")


def check_valoshka():
    print("\n🔍 Валошка (valoshka/data/)")

    puzzles_path = VALOSHKA_DATA / "puzzles.json"
    if not puzzles_path.exists():
        fail("valoshka/data/puzzles.json is missing")
        return

    puzzles = json.loads(puzzles_path.read_text(encoding="utf-8"))
    if not isinstance(puzzles, list) or not puzzles:
        fail("puzzles.json: expected a non-empty array")
        return

    seen_dates = set()
    bad = 0
    for i, p in enumerate(puzzles):
        where = f"puzzles[{i}]"
        if not isinstance(p.get("date"), str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", p["date"]):
            fail(f"{where}.date is not YYYY-MM-DD: {p.get('date')!r}")
            bad += 1
            continue
        if p["date"] in seen_dates:
            fail(f"{where}.date duplicates {p['date']}")
            bad += 1
        seen_dates.add(p["date"])

        center, outer, answers = p.get("center"), p.get("outer"), p.get("answers")
        if not (isinstance(center, str) and len(center) == 1):
            fail(f"{where}.center must be a single letter")
            bad += 1
            continue
        if not (isinstance(outer, list) and len(outer) == 6 and len(set(outer)) == 6):
            fail(f"{where}.outer must be 6 unique letters")
            bad += 1
            continue
        if center in outer:
            fail(f"{where}: center {center!r} also appears in outer")
            bad += 1
        if not (isinstance(answers, list) and answers and all(isinstance(a, str) for a in answers)):
            fail(f"{where}.answers must be a non-empty string array")
            bad += 1
            continue

        allowed = set(outer) | {center}
        for a in answers:
            if center not in a:
                fail(f"{where}: answer {a!r} does not contain center {center!r}")
                bad += 1
            extra = set(a.replace("'", "")) - allowed
            if extra:
                fail(f"{where}: answer {a!r} uses letters outside the puzzle: {sorted(extra)}")
                bad += 1

    if bad == 0:
        first, last = min(seen_dates), max(seen_dates)
        ok(f"puzzles.json — {len(puzzles)} puzzles ({first} → {last}), all structurally valid")


def main():
    print("\n📦 Validating versioned game data…")
    check_pobach()
    check_valoshka()
    print()
    if failures:
        print(f"❌ {failures} failure(s), {warnings} warning(s)\n")
        sys.exit(1)
    print(f"✅ All data checks passed ({warnings} warning(s)).\n")


if __name__ == "__main__":
    main()
