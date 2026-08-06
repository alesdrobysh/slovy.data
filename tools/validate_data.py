#!/usr/bin/env python3
"""Validate the versioned game data in pobach/data/ and valoshka/data/.

Mirrors the build-time checks in slovy.games and adds format-specific checks
for the generated artifacts. Run from the repository root:

    python3 tools/validate_data.py
"""

import json
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
POBACH_DATA = ROOT / "pobach" / "data"
VALOSHKA_DATA = ROOT / "valoshka" / "data"
VEC_DIMS = 384
EXPECTED_PUZZLES = 365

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


def load_json(path: Path, label: str):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        fail(f"{label}: cannot read valid UTF-8 JSON: {exc}")
        return None


def check_pobach():
    print("\n🔍 Побач (pobach/data/)")

    words_path = POBACH_DATA / "words.json"
    vectors_path = POBACH_DATA / "vectors.bin"
    targets_path = POBACH_DATA / "targets.json"

    for path in (words_path, vectors_path, targets_path):
        if not path.is_file():
            fail(f"{path.relative_to(ROOT)} is missing")
            return

    words = load_json(words_path, "words.json")
    if not isinstance(words, list) or len(words) < 1000:
        fail(
            "words.json: expected a list of ≥1000 words, "
            f"got {type(words).__name__}"
        )
        return
    if not all(isinstance(word, str) and word for word in words):
        fail("words.json: every item must be a non-empty string")
        return
    if any(
        word != word.lower() or any(mark in word for mark in ("’", "ʼ", "`"))
        for word in words
    ):
        fail("words.json: words must be lowercase with normalized apostrophes")
    if len(words) != len(set(words)):
        fail("words.json: contains duplicates")
    else:
        ok(f"words.json — {len(words):,} unique words")

    expected = len(words) * VEC_DIMS
    actual = vectors_path.stat().st_size
    if actual != expected:
        fail(
            f"vectors.bin: {actual:,} bytes, expected {expected:,} "
            f"({len(words):,} × {VEC_DIMS})"
        )
    else:
        ok(f"vectors.bin — size matches {len(words):,} × {VEC_DIMS}")

    targets = load_json(targets_path, "targets.json")
    if not isinstance(targets, dict):
        fail("targets.json: expected an object with 'history' and 'pool'")
        return
    history, pool = targets.get("history"), targets.get("pool")
    if not isinstance(history, dict):
        fail("targets.json: missing 'history' object")
        return
    if not isinstance(pool, list) or not pool:
        fail("targets.json: missing or empty 'pool' array")
        return
    if not all(isinstance(word, str) and word for word in history.values()):
        fail("targets.json: all history values must be non-empty strings")
        return
    if not all(isinstance(word, str) and word for word in pool):
        fail("targets.json: all pool values must be non-empty strings")
        return
    if len(pool) != len(set(pool)):
        fail("targets.json: pool contains duplicates")

    history_keys = list(history)
    if not all(isinstance(key, str) and key.isdigit() for key in history_keys):
        fail("targets.json: history keys must be decimal day indexes")
    elif sorted(map(int, history_keys)) != list(range(len(history_keys))):
        fail("targets.json: history day indexes must be contiguous from 0")

    word_set = set(words)
    pool_set = set(pool)
    missing_history = [word for word in history.values() if word not in pool_set]
    if missing_history:
        warn(
            f"{len(missing_history)} history word(s) missing from pool: "
            f"{missing_history[:5]}"
        )

    target_words = pool_set | set(history.values())
    missing_vectors = sorted(target_words - word_set)
    if missing_vectors:
        fail(
            f"{len(missing_vectors)} target word(s) have no vector: "
            f"{missing_vectors[:5]}"
        )
    else:
        ok(
            f"targets.json — {len(history)} in history, {len(pool)} in pool, "
            "all target words have vectors"
        )


def score_word(word: str, is_pangram: bool) -> int:
    length = len(word.replace("'", ""))
    score = 1 if length == 4 else length
    return score + (7 if is_pangram else 0)


def check_valoshka():
    print("\n🔍 Валошка (valoshka/data/)")

    puzzles_path = VALOSHKA_DATA / "puzzles.json"
    if not puzzles_path.is_file():
        fail("valoshka/data/puzzles.json is missing")
        return

    puzzles = load_json(puzzles_path, "puzzles.json")
    if not isinstance(puzzles, list) or not puzzles:
        fail("puzzles.json: expected a non-empty array")
        return
    if len(puzzles) != EXPECTED_PUZZLES:
        fail(
            f"puzzles.json: expected {EXPECTED_PUZZLES} daily puzzles, "
            f"got {len(puzzles)}"
        )

    seen_dates = set()
    parsed_dates: list[date] = []
    bad = int(len(puzzles) != EXPECTED_PUZZLES)
    for i, puzzle in enumerate(puzzles):
        where = f"puzzles[{i}]"
        if not isinstance(puzzle, dict):
            fail(f"{where} must be an object")
            bad += 1
            continue

        date_text = puzzle.get("date")
        try:
            parsed_date = date.fromisoformat(date_text)
            if parsed_date.isoformat() != date_text:
                raise ValueError
        except (TypeError, ValueError):
            fail(f"{where}.date is not a valid YYYY-MM-DD date: {date_text!r}")
            bad += 1
            continue
        if date_text in seen_dates:
            fail(f"{where}.date duplicates {date_text}")
            bad += 1
        seen_dates.add(date_text)
        parsed_dates.append(parsed_date)

        center = puzzle.get("center")
        outer = puzzle.get("outer")
        answers = puzzle.get("answers")
        pangrams = puzzle.get("pangrams")
        if not (
            isinstance(center, str)
            and len(center) == 1
            and center == center.lower()
            and center != "'"
        ):
            fail(f"{where}.center must be a single lowercase letter")
            bad += 1
            continue
        if not (
            isinstance(outer, list)
            and len(outer) == 6
            and all(
                isinstance(letter, str)
                and len(letter) == 1
                and letter == letter.lower()
                and letter != "'"
                for letter in outer
            )
            and len(set(outer)) == 6
        ):
            fail(f"{where}.outer must be 6 unique lowercase letters")
            bad += 1
            continue
        if center in outer:
            fail(f"{where}: center {center!r} also appears in outer")
            bad += 1
        if not (
            isinstance(answers, list)
            and answers
            and all(isinstance(answer, str) and answer for answer in answers)
        ):
            fail(f"{where}.answers must be a non-empty string array")
            bad += 1
            continue
        if len(answers) != len(set(answers)):
            fail(f"{where}.answers contains duplicates")
            bad += 1

        allowed = set(outer) | {center}
        for answer in answers:
            letters_only = answer.replace("'", "")
            if len(letters_only) < 4:
                fail(f"{where}: answer {answer!r} has fewer than 4 letters")
                bad += 1
            if (
                answer != answer.lower()
                or any(mark in answer for mark in ("’", "ʼ", "`"))
            ):
                fail(f"{where}: answer {answer!r} is not normalized lowercase")
                bad += 1
            if center not in letters_only:
                fail(
                    f"{where}: answer {answer!r} does not contain "
                    f"center {center!r}"
                )
                bad += 1
            extra = set(letters_only) - allowed
            if extra:
                fail(
                    f"{where}: answer {answer!r} uses letters outside "
                    f"the puzzle: {sorted(extra)}"
                )
                bad += 1

        if not (
            isinstance(pangrams, list)
            and pangrams
            and all(isinstance(word, str) for word in pangrams)
        ):
            fail(f"{where}.pangrams must be a non-empty string array")
            bad += 1
            continue
        if len(pangrams) != len(set(pangrams)):
            fail(f"{where}.pangrams contains duplicates")
            bad += 1
        if not set(pangrams).issubset(answers):
            fail(f"{where}.pangrams contains a word not present in answers")
            bad += 1
        for pangram in pangrams:
            if set(pangram.replace("'", "")) != allowed:
                fail(f"{where}: pangram {pangram!r} does not use all 7 letters")
                bad += 1

        expected_score = sum(
            score_word(answer, answer in set(pangrams)) for answer in answers
        )
        max_score = puzzle.get("max_score")
        if not isinstance(max_score, int) or isinstance(max_score, bool):
            fail(f"{where}.max_score must be an integer")
            bad += 1
        elif max_score != expected_score:
            fail(
                f"{where}.max_score is {max_score}, expected {expected_score}"
            )
            bad += 1

    if len(parsed_dates) == len(puzzles):
        for i, (previous, current) in enumerate(
            zip(parsed_dates, parsed_dates[1:]), start=1
        ):
            if current != previous + timedelta(days=1):
                fail(
                    f"puzzles[{i}].date {current} is not the day after "
                    f"{previous}"
                )
                bad += 1

    if bad == 0:
        first, last = parsed_dates[0], parsed_dates[-1]
        ok(
            f"puzzles.json — {len(puzzles)} puzzles ({first} → {last}), "
            "all structurally valid"
        )


def main() -> int:
    global failures, warnings
    failures = 0
    warnings = 0

    print("\n📦 Validating versioned game data…")
    check_pobach()
    check_valoshka()
    print()
    if failures:
        print(f"❌ {failures} failure(s), {warnings} warning(s)\n")
        return 1
    print(f"✅ All data checks passed ({warnings} warning(s)).\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
